"""A native tool call with no result block is dropped from the replayed payload.

Anthropic fails a whole request with `<tool> tool use with id ... was found without a corresponding
<tool>_tool_result block` when a `server_tool_use` or `mcp_tool_use` block goes unpaired. It makes one
exception while every user turn after the call contains only concurrent client-tool results, with
at most text-less `system` entries behind them, where the native result is still in flight. That
exception is what makes the bug survivable
long enough to store: the turn is accepted once, and a later non-result message makes replay fail.

Measured on `claude-sonnet-5-5` — the same history is accepted while every user turn after the call
carries nothing but tool results, and rejected as soon as one with any other content follows, with
no thinking blocks in the history. Pairing is decided on the blocks actually built, so a result that never
arrived and a result whose part didn't render both leave the call unpaired and both drop.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass, replace

import pytest
from pydantic import JsonValue

from pydantic_ai import (
    Agent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettings,
    NativeToolCallPart,
    NativeToolReturnPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import NativeTool, ProcessHistory, ToolSearch
from pydantic_ai.messages import (
    CachePoint,
    ModelResponsePart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    SystemPromptPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.native_tools import MCPServerTool, WebSearchTool
from pydantic_ai.tools import ToolDefinition

from ..._inline_snapshot import snapshot
from ...conftest import RequestCapture, try_import, with_native_system_role
from ..conftest import AnthropicModelFactory, message_shape
from ..test_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

with try_import() as imports_successful:
    from anthropic.types.beta import BetaMessageParam, BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
]

_SEARCH_ID = 'srvtoolu_01EoSNE7k4dUJyGatASCV5qs'
_TOOL_CALL_ID = 'toolu_01WjXqPrN8vKsRt2YbLmZdQe'
_MCP_CALL_ID = 'mcptoolu_01AbCdEfGhIjKlMnOpQrStUv'
_QUESTION = 'Look up the 10-year Treasury duration, then add 2 and 2.'
_FOLLOW_UP = 'In one sentence: does a longer duration mean more interest-rate risk?'

_SEARCH_CALL = NativeToolCallPart(
    tool_name='web_search',
    args={'query': '10-year Treasury modified duration'},
    tool_call_id=_SEARCH_ID,
    provider_name='anthropic',
)
_RENDERABLE_RESULT = [
    {
        'type': 'web_search_result',
        'url': 'https://example.com/treasury',
        'title': 'Treasury duration',
        'encrypted_content': 'encrypted',
    }
]


_MCP_CALL = NativeToolCallPart(
    tool_name=f'{MCPServerTool.kind}:docs',
    args={'tool_name': 'ask_question', 'tool_args': {'question': 'What is the 10-year Treasury duration?'}},
    tool_call_id=_MCP_CALL_ID,
    provider_name='anthropic',
)
_MCP_RETURN = NativeToolReturnPart(
    tool_name=f'{MCPServerTool.kind}:docs',
    content={'content': [{'type': 'text', 'text': '8.1'}], 'is_error': False},
    tool_call_id=_MCP_CALL_ID,
    provider_name='anthropic',
)


def _search_return(content: object) -> NativeToolReturnPart:
    return NativeToolReturnPart(
        tool_name='web_search', content=content, tool_call_id=_SEARCH_ID, provider_name='anthropic'
    )


# The conversation continues past the tool-result turn, which is what turns a survivable in-flight call
# into a permanently unsendable history.
def _continued_history(*response_parts: ModelResponsePart) -> list[ModelMessage]:
    return [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(
            parts=[
                *response_parts,
                ToolCallPart(tool_name='add', args={'a': 2, 'b': 2}, tool_call_id=_TOOL_CALL_ID),
            ]
        ),
        ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
        ModelResponse(parts=[TextPart(content='It is 4.')]),
    ]


@dataclass
class Case:
    id: str
    history: list[ModelMessage]
    expected: list[tuple[str, list[str]]]
    follow_up: bool = True
    expected_call_ids: list[str] | None = None

    def __str__(self) -> str:
        return self.id


CASES = [
    Case(
        'result-never-arrived-drops-the-call',
        _continued_history(_SEARCH_CALL),
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['tool_use']),
                ('user', ['tool_result']),
                ('assistant', ['text']),
                ('user', ['text']),
            ]
        ),
    ),
    Case(
        # A history processor that trims a large search payload to a string leaves a return part with no
        # block shape here, so the result is silently skipped and the call is left unpaired on the wire.
        'unrenderable-result-drops-the-call',
        _continued_history(_SEARCH_CALL, _search_return('[search results trimmed]')),
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['tool_use']),
                ('user', ['tool_result']),
                ('assistant', ['text']),
                ('user', ['text']),
            ]
        ),
    ),
    Case(
        'paired-call-is-kept',
        _continued_history(_SEARCH_CALL, _search_return(_RENDERABLE_RESULT)),
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['server_tool_use', 'web_search_tool_result', 'tool_use']),
                ('user', ['tool_result']),
                ('assistant', ['text']),
                ('user', ['text']),
            ]
        ),
    ),
    Case(
        # Anthropic can deliver the result in the response after the one that called the tool, so pairing
        # is decided across the whole payload rather than within a turn.
        'result-in-a-later-response-is-kept',
        [
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(parts=[_SEARCH_CALL]),
            ModelResponse(parts=[_search_return(_RENDERABLE_RESULT), TextPart(content='It is 8.1.')]),
        ],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['server_tool_use']),
                ('assistant', ['web_search_tool_result', 'text']),
                ('user', ['text']),
            ]
        ),
    ),
    Case(
        # Nothing else was in the turn, so dropping the call leaves no assistant message to send.
        'turn-holding-only-the-call-is-removed',
        [
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(parts=[_SEARCH_CALL]),
            ModelResponse(parts=[TextPart(content='It is 8.1.')]),
        ],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['text']),
                ('user', ['text']),
            ]
        ),
    ),
    Case(
        # The result is still on its way, which is the one shape Anthropic takes an unpaired call in.
        # Dropping it here would break a pause-turn resume, whose whole point is to continue the call.
        'in-flight-call-is-kept',
        [
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(parts=[_SEARCH_CALL, ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID)]),
            ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
        ],
        follow_up=False,
        expected_call_ids=[_SEARCH_ID, _TOOL_CALL_ID],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['server_tool_use', 'tool_use']),
                ('user', ['tool_result']),
            ]
        ),
    ),
    Case(
        # Two tool-result turns can follow the call when the model called two client tools and their
        # results came back separately. Measured as accepted too, so the exemption reads the whole
        # suffix rather than a single turn.
        'in-flight-call-is-kept-behind-two-tool-result-turns',
        [
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(
                parts=[
                    _SEARCH_CALL,
                    ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID),
                    ToolCallPart(tool_name='double', args={}, tool_call_id='toolu_01DoUbLeCaLLiDeNtIfIeR00'),
                ]
            ),
            ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
            ModelRequest(
                parts=[ToolReturnPart(tool_name='double', content='8', tool_call_id='toolu_01DoUbLeCaLLiDeNtIfIeR00')]
            ),
        ],
        follow_up=False,
        expected_call_ids=[_SEARCH_ID, _TOOL_CALL_ID, 'toolu_01DoUbLeCaLLiDeNtIfIeR00'],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['server_tool_use', 'tool_use', 'tool_use']),
                ('user', ['tool_result']),
                ('user', ['tool_result']),
            ]
        ),
    ),
    Case(
        # Kept like any other native call: the result arrives at the start of the next response,
        # and dropping the call makes the model repeat the search.
        'in-flight-tool-search-call-is-kept',
        [
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(
                parts=[
                    NativeToolSearchCallPart(
                        tool_call_id='srv_orphan', provider_name='anthropic', args={'queries': ['weather']}
                    ),
                    ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID),
                ]
            ),
            ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
        ],
        follow_up=False,
        expected_call_ids=['srv_orphan', _TOOL_CALL_ID],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['server_tool_use', 'tool_use']),
                ('user', ['tool_result']),
            ]
        ),
    ),
    Case(
        # `mcp_tool_use` is the other block type Anthropic pairs, and it fails the same way: an
        # unpaired one is rejected with `mcp_tool_use with id ... was found without a corresponding
        # mcp_tool_result block`, measured live against a control with the call removed.
        'mcp-result-never-arrived-drops-the-call',
        _continued_history(_MCP_CALL),
        expected_call_ids=[_TOOL_CALL_ID],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['tool_use']),
                ('user', ['tool_result']),
                ('assistant', ['text']),
                ('user', ['text']),
            ]
        ),
    ),
    Case(
        'in-flight-mcp-call-is-kept',
        [
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(parts=[_MCP_CALL, ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID)]),
            ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
        ],
        follow_up=False,
        expected_call_ids=[_MCP_CALL_ID, _TOOL_CALL_ID],
        expected=snapshot(
            [
                ('user', ['text']),
                ('assistant', ['mcp_tool_use', 'tool_use']),
                ('user', ['tool_result']),
            ]
        ),
    ),
]


def _thinking(signature: str) -> ThinkingPart:
    return ThinkingPart(content='Thinking.', signature=signature, provider_name='anthropic')


_REDACTED = ThinkingPart(content='', id='redacted_thinking', signature='redacted', provider_name='anthropic')
_TRIMMED = _search_return('[search results trimmed]')


@dataclass
class ThinkingCase:
    id: str
    responses: list[list[ModelResponsePart]]
    expected: list[list[str]]
    """The blocks of each assistant message, thinking blocks by their signature."""

    def __str__(self) -> str:
        return self.id


THINKING_CASES = [
    ThinkingCase(
        'trimmed-result',
        [[_thinking('a'), _SEARCH_CALL, _TRIMMED, _thinking('b'), TextPart('Done.')]],
        snapshot([['thinking:a', 'text']]),
    ),
    ThinkingCase(
        'result-never-arrived',
        [[_thinking('a'), _SEARCH_CALL, _thinking('b'), TextPart('Done.')]],
        snapshot([['thinking:a', 'text']]),
    ),
    ThinkingCase(
        'whole-later-run-is-left-out',
        [[_thinking('a'), _MCP_CALL, _thinking('b'), _REDACTED, _SEARCH_CALL, _thinking('c'), TextPart('Done.')]],
        snapshot([['thinking:a', 'text']]),
    ),
    ThinkingCase(
        'later-redacted-thinking',
        [[_thinking('a'), _SEARCH_CALL, _REDACTED, TextPart('Done.')]],
        snapshot([['thinking:a', 'text']]),
    ),
    ThinkingCase(
        'thinking-apart-from-the-drop-is-kept',
        [[_thinking('a'), _SEARCH_CALL, _thinking('b'), TextPart('Hm.'), _thinking('c'), TextPart('Done.')]],
        snapshot([['thinking:a', 'text', 'thinking:c', 'text']]),
    ),
    ThinkingCase(
        'across-two-responses',
        [[_thinking('a'), _SEARCH_CALL], [_thinking('b'), TextPart('Done.')]],
        snapshot([['thinking:a'], ['text']]),
    ),
    ThinkingCase(
        'across-a-response-that-is-only-a-dropped-call',
        [[_thinking('a')], [_SEARCH_CALL], [_thinking('b')]],
        snapshot([['thinking:a']]),
    ),
    # The controls below go out as they did before thinking was ever left out.
    ThinkingCase(
        'renderable-result',
        [[_thinking('a'), _SEARCH_CALL, _search_return(_RENDERABLE_RESULT), _thinking('b'), TextPart('Done.')]],
        snapshot([['thinking:a', 'server_tool_use', 'web_search_tool_result', 'thinking:b', 'text']]),
    ),
    ThinkingCase(
        'side-by-side-without-a-drop',
        [[_thinking('a'), _thinking('b'), TextPart('Done.'), _SEARCH_CALL]],
        snapshot([['thinking:a', 'thinking:b', 'text']]),
    ),
    ThinkingCase(
        # Sent as it is because no drop joins these two, though Anthropic checks consecutive assistant messages
        # as one turn and can reject this.
        'two-responses-without-a-drop',
        [[_thinking('a')], [_thinking('b'), TextPart('Done.')]],
        snapshot([['thinking:a'], ['thinking:b', 'text']]),
    ),
    ThinkingCase(
        'text-already-between',
        [[_thinking('a'), TextPart('Searching.'), _SEARCH_CALL, _thinking('b'), TextPart('Done.')]],
        snapshot([['thinking:a', 'text', 'thinking:b', 'text']]),
    ),
]


@pytest.mark.parametrize('case', THINKING_CASES, ids=str)
async def test_dropping_a_call_leaves_out_the_thinking_it_would_join(case: ThinkingCase):
    """Anthropic rejects signed thinking blocks that a dropped call leaves side by side.

    Asserted on the mapper's own output: cassettes match on method and URI only, so they can't pin the payload.
    """
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        *(ModelResponse(parts=parts, provider_name='anthropic') for parts in case.responses),
        ModelRequest(parts=[UserPromptPart(content=_FOLLOW_UP)]),
    ]

    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )

    sent: list[list[str]] = []
    for message in messages:
        content = message['content']
        assert isinstance(content, list)
        if message['role'] == 'assistant':
            blocks: list[str] = []
            for block in content:
                assert isinstance(block, dict)
                if block['type'] == 'thinking':
                    blocks.append(f'thinking:{block["signature"]}')
                else:
                    blocks.append(block['type'])
            sent.append(blocks)
    assert sent == case.expected


@pytest.mark.parametrize('case', CASES, ids=str)
async def test_drop_unpaired_native_tool_calls(case: Case):
    """The outbound payload never carries a native tool call without its result block.

    Asserted on the mapper's own output rather than through a cassette: Anthropic cassettes match on
    method and URI only, so a recorded request plays back green whether the call was dropped or not.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history = [*case.history, *([ModelRequest(parts=[UserPromptPart(content=_FOLLOW_UP)])] if case.follow_up else [])]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    rendered_messages: list[JsonValue] = []
    for message in messages:
        role = message['role']
        assert isinstance(role, str)
        content = message['content']
        assert isinstance(content, list)

        rendered_blocks: list[JsonValue] = []
        for block in content:
            assert isinstance(block, dict)
            block_type = block.get('type')
            assert isinstance(block_type, str)
            rendered_blocks.append({'type': block_type})
        rendered_messages.append({'role': role, 'content': rendered_blocks})

    assert message_shape({'messages': rendered_messages}) == case.expected
    if case.expected_call_ids is not None:
        call_ids: list[str] = []
        for message in messages:
            content = message['content']
            assert isinstance(content, list)
            for block in content:
                if isinstance(block, dict) and isinstance(block_id := block.get('id'), str):
                    call_ids.append(block_id)
        assert call_ids == case.expected_call_ids


def _shape(messages: list[BetaMessageParam]) -> list[tuple[str, list[str]]]:
    """The shared `message_shape` digest of mapped `messages`."""
    rendered_messages: list[JsonValue] = []
    for message in messages:
        content = message['content']
        assert isinstance(content, list)
        rendered_blocks: list[JsonValue] = []
        for block in content:
            assert isinstance(block, dict)
            block_type = block.get('type')
            assert isinstance(block_type, str)
            rendered_blocks.append({'type': block_type})
        rendered_messages.append({'role': message['role'], 'content': rendered_blocks})
    return message_shape({'messages': rendered_messages})


def _call_ids(messages: list[BetaMessageParam]) -> list[str]:
    """The `id` of every block that carries one, in payload order."""
    ids: list[str] = []
    for message in messages:
        content = message['content']
        assert isinstance(content, list)
        for block in content:
            assert isinstance(block, dict)
            if isinstance(block_id := block.get('id'), str):
                ids.append(block_id)
    return ids


async def test_unpaired_native_tool_call_is_kept_behind_a_tool_addition_system_entry():
    """A waiting native call survives a text-less `system` entry behind the tool results.

    Anthropic delivers the in-flight result at the start of the next response even when a
    `tool_addition` entry follows the tool-result turn, so dropping the call here would make the
    model repeat the search. Asserted on the mapper's own output: Anthropic cassettes match on
    method and URI only, so a recorded request plays back green whether the call was dropped or not.
    """
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[_SEARCH_CALL, ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID)]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID),
                ToolAvailabilityDeltaPart(tools_added=['pay_rent']),
            ]
        ),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history,
        ModelRequestParameters(
            function_tools=[ToolDefinition(name='add'), ToolDefinition(name='pay_rent', defer_loading=True)],
            tool_visibility={'pay_rent': 'deferred'},
        ),
        AnthropicModelSettings(),
    )
    assert _shape(messages) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['server_tool_use', 'tool_use']),
            ('user', ['tool_result']),
            ('system', ['tool_addition']),
        ]
    )
    assert _call_ids(messages) == [_SEARCH_ID, _TOOL_CALL_ID]


async def test_unpaired_native_tool_call_is_dropped_behind_a_text_system_entry():
    """A waiting native call is dropped when the following `system` entry carries text.

    On Haiku 5.5 the text entry puts an end-of-tool-results text block in the tool-result turn,
    and Anthropic rejects a waiting call whose following user turn holds anything but tool
    results, so the call has to go. Asserted on the mapper's own output, like the kept case above.
    """
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='x'), profile=with_native_system_role)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[_SEARCH_CALL, ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID)]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID),
                SystemPromptPart(content='Always answer in French.'),
            ]
        ),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert _shape(messages) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['tool_use']),
            ('user', ['tool_result', 'text']),
            ('system', ['text']),
        ]
    )


async def test_thinking_beside_a_call_kept_behind_a_tool_addition_survives():
    """Signed thinking next to a call kept behind a `tool_addition` is left in place.

    `leave_out_thinking_joined_by_drops` shares the trailing-run boundary with the drop pass; now
    that the call behind a text-less entry is kept rather than dropped, no thinking block is joined
    to another by that decision, so the signed block must survive untouched. Asserted on the
    mapper's own output, like the kept case above.
    """
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(
            parts=[_thinking('sig'), _SEARCH_CALL, ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID)],
            provider_name='anthropic',
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID),
                ToolAvailabilityDeltaPart(tools_added=['pay_rent']),
            ]
        ),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history,
        ModelRequestParameters(
            function_tools=[ToolDefinition(name='add'), ToolDefinition(name='pay_rent', defer_loading=True)],
            tool_visibility={'pay_rent': 'deferred'},
        ),
        AnthropicModelSettings(),
    )
    assert _shape(messages) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['thinking', 'server_tool_use', 'tool_use']),
            ('user', ['tool_result']),
            ('system', ['tool_addition']),
        ]
    )
    assert _call_ids(messages) == [_SEARCH_ID, _TOOL_CALL_ID]
    thinking_signatures = [
        block.get('signature')
        for message in messages
        for block in (message['content'] if isinstance(message['content'], list) else [])
        if isinstance(block, dict) and block.get('type') == 'thinking'
    ]
    assert thinking_signatures == ['sig']


async def test_unpaired_native_tool_call_is_kept_when_a_tool_addition_falls_between_tool_results():
    """A `tool_addition` arriving between two tool-result turns does not end the trailing run.

    The model called two client tools in parallel with the search; the availability delta lands
    between their separate results. Asserted on the mapper's own output, like the kept case above.
    """
    double_id = 'toolu_01DoUbLeCaLLiDeNtIfIeR00'
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(
            parts=[
                _SEARCH_CALL,
                ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID),
                ToolCallPart(tool_name='double', args={}, tool_call_id=double_id),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID),
                ToolAvailabilityDeltaPart(tools_added=['pay_rent']),
            ]
        ),
        ModelRequest(parts=[ToolReturnPart(tool_name='double', content='8', tool_call_id=double_id)]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history,
        ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='add'),
                ToolDefinition(name='double'),
                ToolDefinition(name='pay_rent', defer_loading=True),
            ],
            tool_visibility={'pay_rent': 'deferred'},
        ),
        AnthropicModelSettings(),
    )
    assert _shape(messages) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['server_tool_use', 'tool_use', 'tool_use']),
            ('user', ['tool_result']),
            ('user', ['tool_result']),
            ('system', ['tool_addition']),
        ]
    )
    assert _call_ids(messages) == [_SEARCH_ID, _TOOL_CALL_ID, double_id]


async def test_unpaired_native_tool_call_is_dropped_behind_a_system_group_with_text():
    """A consecutive `system` group carrying any text ends the trailing run as a whole.

    A `tool_addition` and a text instruction in the same trailing section are judged together;
    the text ends the run, so the waiting call drops, exactly as behind the text entry alone.
    Asserted on the mapper's own output, like the dropped case above.
    """
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key='x'), profile=with_native_system_role)
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[_SEARCH_CALL, ToolCallPart(tool_name='add', args={}, tool_call_id=_TOOL_CALL_ID)]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID),
                ToolAvailabilityDeltaPart(tools_added=['pay_rent']),
                SystemPromptPart(content='Always answer in French.'),
            ]
        ),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history,
        ModelRequestParameters(
            function_tools=[ToolDefinition(name='add'), ToolDefinition(name='pay_rent', defer_loading=True)],
            tool_visibility={'pay_rent': 'deferred'},
        ),
        AnthropicModelSettings(),
    )
    assert _shape(messages) == snapshot(
        [
            ('user', ['text']),
            ('assistant', ['tool_use']),
            ('user', ['tool_result', 'text']),
            ('system', ['text', 'tool_addition']),
        ]
    )
    assert _call_ids(messages) == [_TOOL_CALL_ID]


async def test_drop_unpaired_native_tool_calls_on_a_run_with_no_preceding_turn():
    """A payload that is only the trailing run itself is left alone.

    The scan exhausts the list without meeting a preceding message; there is no call ahead of the
    run to drop. Asserted on the mapper's own output, like the kept case above.
    """
    model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='add', content='ok', tool_call_id=_TOOL_CALL_ID),
                ToolAvailabilityDeltaPart(tools_added=['pay_rent']),
            ]
        )
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history,
        ModelRequestParameters(
            function_tools=[ToolDefinition(name='add'), ToolDefinition(name='pay_rent', defer_loading=True)],
            tool_visibility={'pay_rent': 'deferred'},
        ),
        AnthropicModelSettings(),
    )
    assert _shape(messages) == snapshot([('user', ['tool_result']), ('system', ['tool_addition'])])


async def test_mcp_call_answered_by_its_replayed_result_is_kept():
    """A replayed MCP result pairs its call, so neither block is dropped.

    Asserted whole rather than through `message_shape`: it is the result's `tool_use_id` that has to
    match the call's `id`.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        _continued_history(_MCP_CALL, _MCP_RETURN), ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages][1] == snapshot(
        {
            'role': 'assistant',
            'content': [
                {
                    'id': 'mcptoolu_01AbCdEfGhIjKlMnOpQrStUv',
                    'type': 'mcp_tool_use',
                    'server_name': 'docs',
                    'name': 'ask_question',
                    'input': {'question': 'What is the 10-year Treasury duration?'},
                },
                {
                    'content': [{'type': 'text', 'text': '8.1'}],
                    'is_error': False,
                    'tool_use_id': 'mcptoolu_01AbCdEfGhIjKlMnOpQrStUv',
                    'type': 'mcp_tool_result',
                },
                {'id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe', 'type': 'tool_use', 'name': 'add', 'input': {'a': 2, 'b': 2}},
            ],
        }
    )


async def test_dropped_call_keeps_the_cache_boundary():
    """A breakpoint authored earlier in the payload stays where it is when the call's turn goes away.

    The turn holding the unpaired call carries no breakpoint of its own here, so removing it must not
    disturb one: moving the boundary forward would cache content the user placed outside it, and
    losing it would silently re-process the tail on every later request.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=[_QUESTION, CachePoint()])]),
        ModelResponse(parts=[_SEARCH_CALL]),
        ModelResponse(parts=[TextPart(content='It is 8.1.')]),
        ModelRequest(parts=[UserPromptPart(content=_FOLLOW_UP)]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'Look up the 10-year Treasury duration, then add 2 and 2.',
                        'type': 'text',
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    }
                ],
            },
            {'role': 'assistant', 'content': [{'text': 'It is 8.1.', 'type': 'text'}]},
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )


_THINKING = ThinkingPart(content='Searching for the duration.', signature='sig', provider_name='anthropic')


async def test_dropped_call_skips_a_block_that_cannot_carry_the_boundary():
    """The breakpoint walks back past a `thinking` block, which takes no `cache_control`.

    An assistant turn that reasons before calling a server tool renders `[thinking, server_tool_use]`,
    so the block right before the dropped one is routinely one that would raise if handed the boundary.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[TextPart(content='Searching.'), _THINKING, _SEARCH_CALL], provider_name='anthropic'),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), _FOLLOW_UP])]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'Look up the 10-year Treasury duration, then add 2 and 2.', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {'text': 'Searching.', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}},
                    {'thinking': 'Searching for the duration.', 'signature': 'sig', 'type': 'thinking'},
                ],
            },
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )


async def test_dropped_call_hands_the_boundary_back_a_message_when_its_turn_cannot_carry_it():
    """A turn left holding only a `thinking` block passes the breakpoint to the message before it.

    Nothing in the assistant turn can carry `cache_control` once the call is gone, and dropping the
    breakpoint instead would silently re-process the whole tail on every later request.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[_THINKING, _SEARCH_CALL], provider_name='anthropic'),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), _FOLLOW_UP])]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'Look up the 10-year Treasury duration, then add 2 and 2.',
                        'type': 'text',
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    }
                ],
            },
            {
                'role': 'assistant',
                'content': [{'thinking': 'Searching for the duration.', 'signature': 'sig', 'type': 'thinking'}],
            },
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )


async def test_dropped_call_that_opens_the_payload_gives_up_its_boundary():
    """A breakpoint with nothing before it to hold it is lost rather than failing the request.

    Nothing precedes the dropped block, so there is no cacheable block anywhere to walk back to. The
    `CachePoint` that authored the boundary lived on the block going away, so a raise here would fail
    a request over a breakpoint the user can no longer see.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelResponse(parts=[_SEARCH_CALL], provider_name='anthropic'),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), _FOLLOW_UP])]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            }
        ]
    )


async def test_dropped_call_hands_its_boundary_across_a_turn_that_cannot_carry_it():
    """The search for a carrier crosses message boundaries, not just the dropped block's own turn.

    The message before the dropped one holds a lone `thinking` block, which takes no `cache_control`,
    so the nearest block that can carry the boundary is two turns back.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[_THINKING], provider_name='anthropic'),
        ModelResponse(parts=[_SEARCH_CALL], provider_name='anthropic'),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), _FOLLOW_UP])]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'Look up the 10-year Treasury duration, then add 2 and 2.',
                        'type': 'text',
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    }
                ],
            },
            {
                'role': 'assistant',
                'content': [{'thinking': 'Searching for the duration.', 'signature': 'sig', 'type': 'thinking'}],
            },
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )


async def test_dropped_call_hands_its_boundary_to_a_replayed_mcp_result():
    """A replayed MCP result before the dropped call takes over the breakpoint the call carried.

    It shares an assistant turn with a native call whenever the model used both, and as the nearest
    preceding block that can carry `cache_control` it is where the boundary moves to.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(
            parts=[
                NativeToolReturnPart(
                    tool_name=f'{MCPServerTool.kind}:docs',
                    content={'content': [{'type': 'text', 'text': '8.1'}], 'is_error': False},
                    tool_call_id=_MCP_CALL_ID,
                    provider_name='anthropic',
                ),
                _SEARCH_CALL,
            ],
            provider_name='anthropic',
        ),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), _FOLLOW_UP])]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'Look up the 10-year Treasury duration, then add 2 and 2.', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {
                        'content': [{'type': 'text', 'text': '8.1'}],
                        'is_error': False,
                        'tool_use_id': 'mcptoolu_01AbCdEfGhIjKlMnOpQrStUv',
                        'type': 'mcp_tool_result',
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    }
                ],
            },
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )


async def test_dropped_call_hands_its_cache_boundary_to_the_block_before_it():
    """A breakpoint that landed *on* the dropped block moves back one block rather than vanishing.

    A `CachePoint` opening a user message has nothing to attach to there, so it attaches to the end of
    the previous message — which is the assistant turn holding the unpaired call. Dropping that block
    silently would take the breakpoint with it and re-process the tail on every later request.
    """
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(api_key='x'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
        ModelResponse(parts=[TextPart(content='Searching.'), _SEARCH_CALL]),
        ModelRequest(parts=[UserPromptPart(content=[CachePoint(), _FOLLOW_UP])]),
    ]
    _, messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        history, ModelRequestParameters(), AnthropicModelSettings()
    )
    assert [dict(message) for message in messages] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'Look up the 10-year Treasury duration, then add 2 and 2.', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {'text': 'Searching.', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}
                ],
            },
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )


async def test_orphaned_tool_search_call_is_dropped_through_an_agent_run(allow_model_requests: None):
    """A tool search left unpaired by a finished turn is dropped through an agent run, not only through the mapper.

    Anthropic emits a `tool_search_tool_*` server tool use alongside a client `tool_use` and ends the
    turn before delivering the result block
    (https://github.com/anthropics/anthropic-sdk-python/issues/1325), so this is the shape a
    `ToolSearch()` run stores when it stops there. The new prompt ends the in-flight window, so the
    call has to drop for the request to be accepted.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='ok', type='text')], BetaUsage(input_tokens=5, output_tokens=5))
    )
    model = AnthropicModel('claude-sonnet-4-5', provider=AnthropicProvider(anthropic_client=mock_client))
    agent = Agent(model, capabilities=[ToolSearch()])

    @agent.tool_plain
    def send_status(message: str) -> str:  # pragma: no cover
        return 'ok'

    @agent.tool_plain(defer_loading=True)
    def pay_rent() -> str:  # pragma: no cover
        return 'paid'

    history: list[ModelMessage] = [
        ModelRequest.user_text_prompt('pay rent and send status'),
        ModelResponse(
            parts=[
                NativeToolSearchCallPart(
                    tool_call_id='srv_orphan',
                    provider_name='anthropic',
                    args={'queries': ['pay.*']},
                    provider_details={'strategy': 'regex'},
                ),
                ToolCallPart(tool_name='send_status', args={'message': 'looking'}, tool_call_id='cl_1'),
            ],
            provider_name='anthropic',
        ),
        ModelRequest(parts=[ToolReturnPart(tool_name='send_status', content='ok', tool_call_id='cl_1')]),
    ]
    await agent.run('continue', message_history=history)

    assert message_shape(get_mock_chat_completion_kwargs(mock_client)[0]) == snapshot(
        [('user', ['text']), ('assistant', ['tool_use']), ('user', ['tool_result', 'text'])]
    )


@pytest.mark.vcr
@pytest.mark.parametrize('transport', ['direct', 'bedrock', 'mantle'])
async def test_in_flight_tool_search_call_is_answered_in_the_next_response(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
    request: pytest.FixtureRequest,
    transport: str,
):
    """A tool search the model runs alongside a client tool call is kept, and its result arrives next.

    The API stops for the client tool without returning the search result
    (https://github.com/anthropics/anthropic-sdk-python/issues/1325) and delivers it at the start of
    the next response, as long as the request still carries the call. Dropping the call made the
    model search again (https://github.com/pydantic/pydantic-ai/issues/10966). Recorded on the direct
    API, the legacy Bedrock InvokeModel API and the Bedrock Messages API, which all accept the shape.
    """
    if transport == 'bedrock':
        client = request.getfixturevalue('anthropic_bedrock_client')
        model = AnthropicModel('global.anthropic.claude-opus-5-5', provider=AnthropicProvider(anthropic_client=client))
    elif transport == 'mantle':
        client = request.getfixturevalue('anthropic_bedrock_mantle_client')
        model = AnthropicModel('anthropic.claude-opus-5-5', provider=AnthropicProvider(anthropic_client=client))
    else:
        model = anthropic_model('claude-opus-5-5', capture=True)
    agent = Agent(model, capabilities=[ToolSearch()])

    @agent.tool_plain
    def send_status(message: str) -> str:
        """Send a status update to the user."""
        return 'sent'

    @agent.tool_plain(defer_loading=True)
    def pay_rent() -> str:
        """Pay this month's rent."""
        return 'paid'

    result = await agent.run(
        'Do two things in parallel in this single response, without waiting for either: '
        "call `send_status` with message 'starting', and search for a tool that can pay rent. "
        'Then pay the rent.'
    )

    responses = [message for message in result.all_messages() if isinstance(message, ModelResponse)]
    assert [
        [part.part_kind for part in response.parts if not isinstance(part, ThinkingPart)] for response in responses
    ] == (
        snapshot(
            [
                ['tool-call', 'builtin-tool-call'],
                ['builtin-tool-return', 'tool-call'],
                ['text'],
            ]
        )
    )
    [search_call] = [part for part in responses[0].parts if isinstance(part, NativeToolSearchCallPart)]
    [search_return] = [part for part in responses[1].parts if isinstance(part, NativeToolSearchReturnPart)]
    assert search_return.tool_call_id == search_call.tool_call_id
    assert message_shape(request_capture.bodies()[1]) == snapshot(
        [('user', ['text']), ('assistant', ['tool_use', 'server_tool_use']), ('user', ['tool_result'])]
    )


@pytest.mark.vcr
async def test_unpaired_native_tool_call_history_is_accepted(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
):
    """Anthropic answers a history that carries an unpaired native tool call.

    The live half: this exact history is rejected with `web_search tool use with id ... was found
    without a corresponding web_search_tool_result block` when the call is replayed, so the recorded
    200 is the assertion. The body read off the wire pins that the call is what went missing and the
    rest of the turn survived.
    """
    model: AnthropicModel = anthropic_model('claude-sonnet-5-5', capture=True)
    agent = Agent(model)

    @agent.tool_plain
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return '4'  # pragma: no cover

    result = await agent.run(_FOLLOW_UP, message_history=_continued_history(_SEARCH_CALL))

    body = request_capture.body('/v1/messages')
    assert body['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'Look up the 10-year Treasury duration, then add 2 and 2.', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {
                        'id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_use',
                        'name': 'add',
                        'input': {'a': 2, 'b': 2},
                    }
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_result',
                        'content': [{'text': '4', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
            {'role': 'assistant', 'content': [{'text': 'It is 4.', 'type': 'text'}]},
            {
                'role': 'user',
                'content': [
                    {'text': 'In one sentence: does a longer duration mean more interest-rate risk?', 'type': 'text'}
                ],
            },
        ]
    )
    assert result.output == snapshot(
        """\
Yes, a longer duration means a bond's price is more sensitive to interest-rate changes, so it carries more interest-rate risk.

I also need to correct my last reply. I couldn't look up the 10-year Treasury duration because I don't have a tool for that, and I should have said so instead of only giving the sum. As a rough guide, a 10-year Treasury's modified duration is usually about 8 to 9 years, but check a current source for the exact figure.\
"""
    )


# The server name on the block has to match a declared MCP server, so the live call names the one
# `test_anthropic_mcp_servers` already records against. The tool name has to be one that server
# currently lists too: an unknown one is rejected as "not available", with no in-flight exemption.
_LIVE_MCP_CALL = NativeToolCallPart(
    tool_name=f'{MCPServerTool.kind}:deepwiki',
    args={
        'tool_name': 'ask_wiki_question',
        'tool_args': {'question': 'What is pydantic-ai?', 'repoName': 'pydantic/pydantic-ai'},
    },
    tool_call_id='mcptoolu_01SAss3KEwASziHZoMR6HcZU',
    provider_name='anthropic',
)


def _trim_search_results(messages: list[ModelMessage]) -> list[ModelMessage]:
    """A history processor that replaces each web search payload with a note."""
    return [
        replace(
            message,
            parts=[
                replace(part, content='[search results trimmed]') if isinstance(part, NativeToolReturnPart) else part
                for part in message.parts
            ],
        )
        if isinstance(message, ModelResponse)
        else message
        for message in messages
    ]


@pytest.mark.vcr
async def test_trimmed_search_between_thinking_blocks_is_accepted(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
):
    """Anthropic answers a thinking turn whose web search results a history processor trimmed."""
    model: AnthropicModel = anthropic_model('claude-haiku-5-5', capture=True)
    settings = ModelSettings(thinking=True)
    search = NativeTool(WebSearchTool())
    first = await Agent(model, capabilities=[search]).run(
        'Search the web once for the latest stable CPython version, think about the result, then answer in one line.',
        model_settings=settings,
    )

    trimming_agent = Agent(model, capabilities=[search, ProcessHistory(_trim_search_results)])
    result = await trimming_agent.run(
        'Now say it in five words, without searching.', message_history=first.all_messages(), model_settings=settings
    )

    response = first.all_messages()[-1]
    assert [type(part).__name__ for part in response.parts] == snapshot(
        [
            'ThinkingPart',
            'NativeToolCallPart',
            'NativeToolCallPart',
            'NativeToolReturnPart',
            'NativeToolReturnPart',
            'NativeToolCallPart',
            'NativeToolReturnPart',
            'ThinkingPart',
            'TextPart',
            'TextPart',
            'TextPart',
        ]
    )
    assert message_shape(request_capture.body('/v1/messages', index=-1)) == snapshot(
        [('user', ['text']), ('assistant', ['thinking', 'text', 'text', 'text']), ('user', ['text'])]
    )
    assert result.output


@pytest.mark.vcr
async def test_in_flight_mcp_call_history_is_accepted(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
):
    """Anthropic answers a history carrying an unpaired `mcp_tool_use` whose result is in flight.

    The in-flight exemption is written against the block type rather than one tool, and a continued
    conversation is what was measured as rejected for `mcp_tool_use`. This records the other side for
    the same block type, so keeping it rests on a 200 rather than on the `server_tool_use` result.
    """
    model: AnthropicModel = anthropic_model('claude-sonnet-5-5', capture=True)
    agent = Agent(model, capabilities=[NativeTool(MCPServerTool(id='deepwiki', url='https://mcp.deepwiki.com/mcp'))])

    @agent.tool_plain
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return '4'  # pragma: no cover

    result = await agent.run(
        message_history=[
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(
                parts=[
                    _LIVE_MCP_CALL,
                    ToolCallPart(tool_name='add', args={'a': 2, 'b': 2}, tool_call_id=_TOOL_CALL_ID),
                ]
            ),
            ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
        ]
    )

    body = request_capture.body('/v1/messages')
    assert body['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'Look up the 10-year Treasury duration, then add 2 and 2.', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {
                        'id': 'mcptoolu_01SAss3KEwASziHZoMR6HcZU',
                        'type': 'mcp_tool_use',
                        'server_name': 'deepwiki',
                        'name': 'ask_wiki_question',
                        'input': {'question': 'What is pydantic-ai?', 'repoName': 'pydantic/pydantic-ai'},
                    },
                    {
                        'id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_use',
                        'name': 'add',
                        'input': {'a': 2, 'b': 2},
                    },
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_result',
                        'content': [{'text': '4', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
        ]
    )
    assert result.output == snapshot("""\
2 + 2 = 4.

I couldn't look up the 10-year Treasury duration. My only lookup tool is DeepWiki, which answers questions about GitHub repositories, and it has no market data. I should have said so before calling it. Instead I ran a query about an unrelated repo (pydantic-ai), and that result has nothing to do with your question, so please ignore it.

From general knowledge, a 10-year Treasury note has a modified duration of about 8 to 9 years. That's a rough figure. The exact number depends on the coupon and the current yield. For a par bond yielding about 4%, Macaulay duration is roughly 8.2 years. For current figures, check a source like Bloomberg or the iShares fact sheet for the IEF ETF.\
""")


@pytest.mark.vcr
async def test_in_flight_native_tool_call_history_is_accepted(
    allow_model_requests: None,
    anthropic_model: AnthropicModelFactory,
    request_capture: RequestCapture,
):
    """Anthropic answers a history whose unpaired call is still in flight, so keeping it is safe.

    The kept side of the same claim the drop rests on. Dropping a call here would break a pause-turn
    resume, whose whole point is to continue it, and the payload still goes out unpaired — so the
    recorded 200 is the assertion, with the body read off the wire pinning that the call survived.
    """
    model: AnthropicModel = anthropic_model('claude-sonnet-5-5', capture=True)
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool())])

    @agent.tool_plain
    def add(a: int, b: int) -> str:
        """Add two numbers."""
        return '4'  # pragma: no cover

    result = await agent.run(
        message_history=[
            ModelRequest(parts=[UserPromptPart(content=_QUESTION)]),
            ModelResponse(
                parts=[
                    _SEARCH_CALL,
                    ToolCallPart(tool_name='add', args={'a': 2, 'b': 2}, tool_call_id=_TOOL_CALL_ID),
                ]
            ),
            ModelRequest(parts=[ToolReturnPart(tool_name='add', content='4', tool_call_id=_TOOL_CALL_ID)]),
        ]
    )

    body = request_capture.body('/v1/messages')
    assert body['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'Look up the 10-year Treasury duration, then add 2 and 2.', 'type': 'text'}],
            },
            {
                'role': 'assistant',
                'content': [
                    {
                        'id': 'srvtoolu_01EoSNE7k4dUJyGatASCV5qs',
                        'type': 'server_tool_use',
                        'name': 'web_search',
                        'input': {'query': '10-year Treasury modified duration'},
                    },
                    {
                        'id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_use',
                        'name': 'add',
                        'input': {'a': 2, 'b': 2},
                    },
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'toolu_01WjXqPrN8vKsRt2YbLmZdQe',
                        'type': 'tool_result',
                        'content': [{'text': '4', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
        ]
    )
    assert result.output == snapshot("""\
**10-year Treasury duration:** One source, a Treasury yield and duration tracker, lists the current 10-year note with a modified duration of 7.8 years and a DV01 of $781 per $1MM, at a yield of 4.96%. That site says its durations are indicative. It calculates them using discount rates derived from the Treasury par yield curve itself.

The figure depends on the specific note, its coupon and its yield. A CME paper from 2020 showed a 10-year note (1½% Feb 2030) with a modified duration of 9.198 years at a 0.87% yield. Duration is longer when yields and coupons are lower. A 10-year Treasury today typically falls around 7–8 years.

**2 + 2 = 4**\
""")
