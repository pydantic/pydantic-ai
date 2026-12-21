"""Anthropic accepts the wire shape a carried-over `ThinkingPart` produces.

`tests/test_thinking_placement.py` pins *where* the mapper puts an unsigned or foreign
`ThinkingPart` when the profile carries `mimics_assistant_message_formatting`: in a `user` message of its
own, ahead of the assistant turn it was produced in. That placement is only safe if Anthropic takes it,
and the hardest shape it can produce is this one — two consecutive `user` messages, the first holding a
`tool_result` block and the second plain text, which is what a tool-using agent hits on every step after
the first. Anthropic combines consecutive same-role turns, so the carried reasoning ends up directly
behind a tool result inside a single user message.

This is the live half of that pin: the request is built by `AnthropicModel` itself, read off the wire
rather than out of the recording, and answered with a real 200.
"""

from __future__ import annotations as _annotations

from typing import TYPE_CHECKING

import pytest

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import ToolSearch
from pydantic_ai.messages import NativeToolSearchCallPart, NativeToolSearchReturnPart
from pydantic_ai.profiles import ModelProfile

from ..._inline_snapshot import snapshot
from ...cassette_utils import single_request_body
from ...conftest import try_import
from ..conftest import AnthropicModelFactory, RequestCapture, content_blocks, message_shape

if TYPE_CHECKING:
    from cassetter import Cassette

with try_import() as imports_successful:
    from anthropic import AsyncAnthropicBedrock

    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
    pytest.mark.vcr,
]

_QUESTION = 'What is the modified duration of the 10-year Treasury?'
_REASONING = (
    'Duration measures price sensitivity to rates, and the lookup came back with 8.1 for the 10-year, so a '
    '1% move in yields is worth roughly 8% of price.'
)
_ANSWER = 'About 8.1 years, so a 1% rate move is worth roughly 8% of its price.'
_FOLLOW_UP = 'In one sentence: does a longer duration mean more or less interest-rate risk?'
_TOOL_CALL_ID = 'toolu_01WjXqPrN8vKsRt2YbLmZdQe'

# The tool call resolves within the history, so the turn ahead of the reasoning renders as a user message
# holding a `tool_result` block. The `ThinkingPart` is unsigned and carries no `provider_name` — the shape
# left by storage round-trips, history processors, and other models in a `FallbackModel` chain — so it
# can't ride the native reasoning channel and is carried in the user turn instead.
_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
    ModelResponse(
        parts=[ToolCallPart(tool_name='treasury_duration', args={'tenor_years': 10}, tool_call_id=_TOOL_CALL_ID)]
    ),
    ModelRequest(parts=[ToolReturnPart(tool_name='treasury_duration', content='8.1', tool_call_id=_TOOL_CALL_ID)]),
    ModelResponse(parts=[ThinkingPart(content=_REASONING), TextPart(content=_ANSWER)]),
]


# The same trigger without the tool exchange: the whole claim on this transport is that two consecutive
# `user` turns are accepted, and a tool call would only add a second thing that could fail.
_PLAIN_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
    ModelResponse(parts=[ThinkingPart(content=_REASONING), TextPart(content=_ANSWER)]),
]


async def test_carried_thinking_accepted_after_tool_result(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
):
    """Anthropic answers a request whose carried reasoning follows a `tool_result` in a user turn of its own.

    The snapshot is the body as sent, so it also pins that the reasoning is *not* in the assistant turn:
    that turn carries only the answer text the user saw. The recorded 200 behind `result.output` is the
    point — the placement the mapper chose is one the API accepts.
    """
    model: AnthropicModel = anthropic_model(
        'claude-sonnet-5-5', capture=True, profile=ModelProfile(drops_carried_thinking=False)
    )
    agent = Agent(model)

    @agent.tool_plain
    def treasury_duration(tenor_years: int) -> str:
        """Modified duration of the on-the-run Treasury at the given tenor."""
        return '8.1'  # pragma: no cover

    result = await agent.run(_FOLLOW_UP, message_history=_HISTORY)

    assert request_capture.body('/v1/messages')['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'What is the modified duration of the 10-year Treasury?', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {
                        'id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_use',
                        'name': 'treasury_duration',
                        'input': {'tenor_years': 10},
                    }
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_result',
                        'content': [{'text': '8.1', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'text': """\
<assistant_thinking>
Duration measures price sensitivity to rates, and the lookup came back with 8.1 for the 10-year, so a 1% move in yields is worth roughly 8% of price.
</assistant_thinking>\
""",
                        'type': 'text',
                    }
                ],
            },
            {
                'role': 'assistant',
                'content': [
                    {'text': 'About 8.1 years, so a 1% rate move is worth roughly 8% of its price.', 'type': 'text'}
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'In one sentence: does a longer duration mean more or less interest-rate risk?',
                        'type': 'text',
                    }
                ],
            },
        ]
    )
    assert result.output == snapshot(
        "A longer duration means more interest-rate risk, because the bond's price moves more for each change in yields."
    )


async def test_carried_thinking_accepted_with_thinking_enabled(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
):
    """The same placement is accepted with extended thinking on, which is where the composition rules are.

    Anthropic only constrains how an assistant turn may open — a `thinking` block first — once thinking is
    enabled, and that is the configuration every user reaching this code path is in: reasoning only exists
    to be carried because the model produced it. The other recording here sends no `thinking` object,
    so it could not have caught a rule that only applies with the `thinking` object present.
    """
    model: AnthropicModel = anthropic_model(
        'claude-sonnet-4-5', capture=True, profile=ModelProfile(drops_carried_thinking=False)
    )
    agent = Agent(
        model, model_settings=AnthropicModelSettings(anthropic_thinking={'type': 'enabled', 'budget_tokens': 1024})
    )

    @agent.tool_plain
    def treasury_duration(tenor_years: int) -> str:
        """Modified duration of the on-the-run Treasury at the given tenor."""
        return '8.1'  # pragma: no cover

    result = await agent.run(_FOLLOW_UP, message_history=_HISTORY)

    body = request_capture.body('/v1/messages')
    assert body['thinking'] == snapshot({'type': 'enabled', 'budget_tokens': 1024})
    assert message_shape(body) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['tool_use']),
            ('user', ['tool_result']),
            ('user', ['text']),
            ('assistant', ['text']),
            ('user', ['text']),
        ]
    )
    assert result.output == snapshot(
        "A longer duration means more interest-rate risk, as the bond's price will be more sensitive to changes in interest rates."
    )


# A `tool_search` call whose result opens the next response
# (https://github.com/pydantic/pydantic-ai/issues/13239): the API stopped for `get_time` before the search result,
# and the response with the result also carries reasoning. The result goes out as an assistant turn of its own,
# ahead of the carried reasoning, so no user turn with text sits between the `server_tool_use` and its result.
_LATE_TOOL_SEARCH_RESULT_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content='Find the weather tool, and also call get_time.')]),
    ModelResponse(
        parts=[
            NativeToolSearchCallPart(
                args={'queries': ['weather']},
                tool_call_id='srvtoolu_01',
                provider_name='anthropic',
                provider_details={'strategy': 'regex'},
            ),
            ToolCallPart('get_time', {}, 'toolu_01'),
        ],
        provider_name='anthropic',
    ),
    ModelRequest(parts=[ToolReturnPart('get_time', '12:00', 'toolu_01')]),
    ModelResponse(
        parts=[
            NativeToolSearchReturnPart(
                content={'discovered_tools': [{'name': 'get_weather'}]},
                tool_call_id='srvtoolu_01',
                provider_name='anthropic',
            ),
            ThinkingPart(content='The search found get_weather, and get_time said 12:00.', provider_name='anthropic'),
            TextPart(content='It is 12:00, and I found get_weather.'),
        ],
        provider_name='anthropic',
    ),
]


@pytest.mark.parametrize(
    ('model_name', 'model_settings', 'expected_thinking'),
    [
        pytest.param('claude-sonnet-5-5', None, None, id='sonnet-5-5'),
        # With extended thinking on, an assistant turn's opening is constrained, and the last assistant turn here
        # opens with text.
        pytest.param(
            'claude-sonnet-4-6',
            {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024}},
            snapshot({'type': 'enabled', 'budget_tokens': 1024}),
            id='sonnet-4-6-thinking',
        ),
    ],
)
async def test_carried_thinking_accepted_after_late_tool_search_result(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
    model_name: str,
    model_settings: AnthropicModelSettings | None,
    expected_thinking: dict[str, object] | None,
):
    """Anthropic answers a request whose late `tool_search_tool_result` is an assistant turn ahead of the reasoning."""
    agent = Agent(
        anthropic_model(model_name, capture=True, profile=ModelProfile(drops_carried_thinking=False)),
        capabilities=[ToolSearch(strategy='regex')],
        model_settings=model_settings,
    )

    @agent.tool_plain
    def get_time() -> str:
        """The current time."""
        return '12:00'  # pragma: no cover

    @agent.tool_plain(defer_loading=True)
    def get_weather(city: str) -> str:
        """The current weather in a city."""
        return 'Sunny'  # pragma: no cover

    result = await agent.run('Thanks. Just say done.', message_history=_LATE_TOOL_SEARCH_RESULT_HISTORY)

    body = request_capture.body('/v1/messages')
    assert body.get('thinking') == expected_thinking
    # The split keeps the tools the search discovered.
    assert content_blocks(body, 'tool_search_tool_result') == snapshot(
        [
            {
                'tool_use_id': 'srvtoolu_01',
                'type': 'tool_search_tool_result',
                'content': {
                    'type': 'tool_search_tool_search_result',
                    'tool_references': [{'tool_name': 'get_weather', 'type': 'tool_reference'}],
                },
            }
        ]
    )
    assert message_shape(body) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['server_tool_use', 'tool_use']),
            ('user', ['tool_result']),
            ('assistant', ['tool_search_tool_result']),
            ('user', ['text']),
            ('assistant', ['text']),
            ('user', ['text']),
        ]
    )
    assert result.output == snapshot('Done.')


# The same late result after text in its response
# (https://github.com/pydantic/pydantic-ai/issues/16040): the text and the result go out as an
# assistant turn ahead of the carried reasoning, so no user turn with text sits between
# the `server_tool_use` and its result.
_LATE_TOOL_SEARCH_RESULT_AFTER_TEXT_HISTORY: list[ModelMessage] = [
    ModelRequest(parts=[UserPromptPart(content='Find the weather tool, and also call get_time.')]),
    ModelResponse(
        parts=[
            NativeToolSearchCallPart(
                args={'queries': ['weather']},
                tool_call_id='srvtoolu_01',
                provider_name='anthropic',
                provider_details={'strategy': 'regex'},
            ),
            ToolCallPart('get_time', {}, 'toolu_01'),
        ],
        provider_name='anthropic',
    ),
    ModelRequest(parts=[ToolReturnPart('get_time', '12:00', 'toolu_01')]),
    ModelResponse(
        parts=[
            TextPart(content='Checking.'),
            NativeToolSearchReturnPart(
                content={'discovered_tools': [{'name': 'get_weather'}]},
                tool_call_id='srvtoolu_01',
                provider_name='anthropic',
            ),
            ThinkingPart(content='The search found get_weather, and get_time said 12:00.', provider_name='anthropic'),
            TextPart(content='It is 12:00, and I found get_weather.'),
        ],
        provider_name='anthropic',
    ),
]


@pytest.mark.parametrize(
    ('model_name', 'model_settings', 'expected_thinking'),
    [
        pytest.param('claude-sonnet-5-5', None, None, id='sonnet-5-5'),
        pytest.param(
            'claude-sonnet-4-6',
            {'anthropic_thinking': {'type': 'enabled', 'budget_tokens': 1024}},
            snapshot({'type': 'enabled', 'budget_tokens': 1024}),
            id='sonnet-4-6-thinking',
        ),
    ],
)
async def test_carried_thinking_accepted_after_late_tool_search_result_following_text(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
    model_name: str,
    model_settings: AnthropicModelSettings | None,
    expected_thinking: dict[str, object] | None,
):
    """Anthropic answers a request whose late `tool_search_tool_result` follows text in its response."""
    agent = Agent(
        anthropic_model(model_name, capture=True, profile=ModelProfile(drops_carried_thinking=False)),
        capabilities=[ToolSearch(strategy='regex')],
        model_settings=model_settings,
    )

    @agent.tool_plain
    def get_time() -> str:
        """The current time."""
        return '12:00'  # pragma: no cover

    @agent.tool_plain(defer_loading=True)
    def get_weather(city: str) -> str:
        """The current weather in a city."""
        return 'Sunny'  # pragma: no cover

    result = await agent.run('Thanks. Just say done.', message_history=_LATE_TOOL_SEARCH_RESULT_AFTER_TEXT_HISTORY)

    body = request_capture.body('/v1/messages')
    assert body.get('thinking') == expected_thinking
    assert content_blocks(body, 'tool_search_tool_result') == snapshot(
        [
            {
                'tool_use_id': 'srvtoolu_01',
                'type': 'tool_search_tool_result',
                'content': {
                    'type': 'tool_search_tool_search_result',
                    'tool_references': [{'tool_name': 'get_weather', 'type': 'tool_reference'}],
                },
            }
        ]
    )
    assert message_shape(body) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['server_tool_use', 'tool_use']),
            ('user', ['tool_result']),
            ('assistant', ['text', 'tool_search_tool_result']),
            ('user', ['text']),
            ('assistant', ['text']),
            ('user', ['text']),
        ]
    )
    assert result.output == snapshot('Done.')


async def test_carried_thinking_accepted_on_bedrock_transport(
    allow_model_requests: None,
    anthropic_bedrock_client: AsyncAnthropicBedrock,
    vcr: Cassette,
):
    """The synthesized turn is accepted on a transport other than the direct Claude API.

    `AnthropicModel` also serves `AsyncAnthropicBedrock`, `AsyncAnthropicVertex`, `AsyncAnthropicFoundry`
    and `AsyncAnthropicBedrockMantle` clients, all of which now emit this turn. Transport support has been
    inferred from docs rather than measured before (Foundry's mid-conversation system messages were excluded
    that way), so the one transport the credentials reach is recorded.
    Vertex, Foundry and Mantle stay inferred from this and from `BedrockConverseModel`'s own coverage.
    """
    model = AnthropicModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=AnthropicProvider(anthropic_client=anthropic_bedrock_client),
        profile=ModelProfile(drops_carried_thinking=False),
    )
    assert model.profile.get('mimics_assistant_message_formatting') is True

    result = await Agent(model).run(_FOLLOW_UP, message_history=_PLAIN_HISTORY)

    assert single_request_body(vcr)['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'What is the modified duration of the 10-year Treasury?', 'type': 'text'}],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'text': """\
<assistant_thinking>
Duration measures price sensitivity to rates, and the lookup came back with 8.1 for the 10-year, so a 1% move in yields is worth roughly 8% of price.
</assistant_thinking>\
""",
                        'type': 'text',
                    }
                ],
            },
            {
                'role': 'assistant',
                'content': [
                    {'text': 'About 8.1 years, so a 1% rate move is worth roughly 8% of its price.', 'type': 'text'}
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'In one sentence: does a longer duration mean more or less interest-rate risk?',
                        'type': 'text',
                    }
                ],
            },
        ]
    )
    assert result.output == snapshot(
        "Longer duration means more interest-rate risk, as the bond's price becomes more sensitive to changes in interest rates."
    )
