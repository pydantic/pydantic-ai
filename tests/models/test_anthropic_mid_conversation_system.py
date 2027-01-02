"""Mid-conversation system prompts on Anthropic.

The Anthropic Messages API accepts a `{'role': 'system'}` entry inside `messages`, so an application
can add an operator instruction partway through a conversation without rewriting the top-level
`system` parameter (and with it the whole cached prefix). Pydantic AI renders a `SystemPromptPart`
outside the first `ModelRequest` that way when the model and client support it, and keeps the
`<system>`-tagged user rendering everywhere else.

The API accepts the entry only directly behind a user turn and directly ahead of an assistant turn
(or the end of the array), so two transforms keep it legal without giving up its authority: it slides
past user turns that ended up behind it, and then, if nothing legal precedes where it landed, gets a
minimal `.` user turn to follow. These tests pin both, in that order — deciding the anchor first put
it between a `tool_use` and its `tool_result` — plus both sides of the `supports_inline_system_prompts`
profile flag, which every client transport now shares, and the cache breakpoint that now lands on the new message.

`tool_addition` / `tool_removal` blocks ride the same entry, so the tests for those live here too.
"""

from __future__ import annotations as _annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from pydantic_ai import (
    Agent,
    CachePoint,
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolOutput,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai._framing import lookalike_note_announcement
from pydantic_ai.exceptions import UserError
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.tools import ToolDefinition

from .._inline_snapshot import snapshot
from ..cassette_utils import request_json, single_request_body
from ..conftest import try_import, with_native_system_role

if TYPE_CHECKING:
    from cassetter import Cassette

with try_import() as imports_successful:
    from anthropic import DEFAULT_TIMEOUT, AsyncAnthropicBedrock, AsyncAnthropicFoundry
    from anthropic.types.beta import BetaTextBlock, BetaToolUseBlock, BetaUsage

    from pydantic_ai.models import ModelRequestParameters
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.models.anthropic._message_passes import END_OF_TOOL_RESULTS_TEXT
    from pydantic_ai.native_tools._tool_search import ToolSearchTool
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from .mock_anthropic import MockAnthropic, completion_message, get_mock_chat_completion_kwargs

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='anthropic not installed'),
    pytest.mark.vcr,
]

INSTRUCTION = 'From now on, every suggestion must include explicit type annotations.'
_CACHE_PREFIX = 'Stable harness state for the mid-conversation cache test.\n' + '\n'.join(
    f'Fact {i:04d}: workspace file {i % 37} has revision {i}, owner {i % 11}, and status verified.' for i in range(50)
)


def has_annotated_signature(text: str, function: str) -> bool:
    """Whether `text` defines `function(a, b)` with both parameters and the return annotated.

    `INSTRUCTION` asks for explicit type annotations, not particular types, and the model picks them (`int`, `float`,
    a `TypeVar`), so a recording is checked for the annotations rather than for one spelling of them.
    """
    return re.search(rf'def {function}\(a: [^,]+, b: [^)]+\) -> [^:]+:', text) is not None


@pytest.fixture
def rendered_requests(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The `system` parameter and `messages` array the adapter renders, per request, as it goes out.

    `single_request_body` reads the request stored in the *cassette*, and VCR is configured to match
    on method, path and host only, so a rendering change still replays its recording and keeps
    asserting the recorded body — the trap `tests/AGENTS.md` calls out. Every test below therefore
    also asserts that what the adapter produces today equals what the recording captured, which is
    what makes the snapshots evidence about live behavior rather than about the file.

    Both halves are captured, not just `messages`: the top-level `system` parameter is the cache
    section this feature exists to leave alone, so a change that emptied it or folded the instruction
    into it would be exactly the regression worth catching, and asserting only the recorded
    `body['system']` would miss it.

    The lists are captured by reference, after `_map_message` but before the caching passes run over
    them, so what the assertions see includes the `cache_control` blocks those passes add — the wire,
    not an intermediate.
    """
    rendered: list[dict[str, Any]] = []
    map_message = AnthropicModel._map_message  # pyright: ignore[reportPrivateUsage]

    async def capture(self: AnthropicModel, *args: Any, **kwargs: Any) -> Any:
        system_prompt, anthropic_messages = await map_message(self, *args, **kwargs)
        rendered.append({'system': system_prompt, 'messages': cast('list[dict[str, Any]]', anthropic_messages)})
        return system_prompt, anthropic_messages

    monkeypatch.setattr(AnthropicModel, '_map_message', capture)
    return rendered


@pytest.fixture
def anthropic_bedrock_client() -> AsyncAnthropicBedrock:
    """An `AsyncAnthropicBedrock` client authenticated by bearer token, defaulted for replay.

    The SDK reads `AWS_BEARER_TOKEN_BEDROCK` into `api_key`, and refuses it alongside SigV4
    credentials, so the token is the only auth this passes. `botocore` only ships under the
    `bedrock` extra.
    """
    pytest.importorskip('botocore')

    return AsyncAnthropicBedrock(
        api_key=os.environ.get('AWS_BEARER_TOKEN_BEDROCK', 'test-bedrock-token'),
        aws_region=os.environ.get('AWS_DEFAULT_REGION', 'us-east-1'),
    )


def message_history() -> list[ModelMessage]:
    """A reviewed-once conversation that a new operator instruction is appended to.

    The trailing request carries only the `SystemPromptPart`; the agent's own user prompt merges
    into it, which is the shape `ctx.enqueue(SystemPromptPart(...))` produces as well.
    """
    return [
        ModelRequest(
            parts=[
                SystemPromptPart(content='You are a code reviewer.'),
                UserPromptPart(content='Review `def add(a, b): return a + b`.'),
            ]
        ),
        ModelResponse(parts=[TextPart(content='Looks fine.')]),
        ModelRequest(parts=[SystemPromptPart(content=INSTRUCTION)]),
    ]


def message_history_with_paired_instruction() -> list[ModelMessage]:
    """The same conversation, with the instruction arriving alongside a user prompt.

    The pairing is what puts a native `system` entry directly behind the request's own user turn.
    Without one, the entry gets an anchor instead (see `..._without_user_turn`), so these are
    the histories where `place_system_messages_before_generation` decides where it ends up.
    """
    history = message_history()
    history[-1] = ModelRequest(
        parts=[SystemPromptPart(content=INSTRUCTION), UserPromptPart(content='Review it again.')]
    )
    return history


@dataclass(frozen=True)
class Case:
    """A model on one side of the `supports_inline_system_prompts` flag, and the wire it produces."""

    id: str
    model: str
    expected_messages: list[dict[str, Any]]
    expected_system: str = 'You are a code reviewer.'


CASES = [
    Case(
        id='inline-system-supported',
        model='claude-opus-5-5',
        expected_messages=snapshot(
            [
                {'role': 'user', 'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}]},
                {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
                {'role': 'user', 'content': [{'text': 'Review it again.', 'type': 'text'}]},
                {
                    'role': 'system',
                    'content': [
                        {
                            'text': 'From now on, every suggestion must include explicit type annotations.',
                            'type': 'text',
                        }
                    ],
                },
            ]
        ),
    ),
    Case(
        id='inline-system-unsupported',
        model='claude-sonnet-5',
        # The system prompt also says what the `<system>` tag means, from the request with the first `<system>` block.
        expected_system=f'{lookalike_note_announcement(system_role=False)}\n\nYou are a code reviewer.',
        expected_messages=snapshot(
            [
                {'role': 'user', 'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}]},
                {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
                {
                    'role': 'user',
                    'content': [
                        {
                            'text': '<system>From now on, every suggestion must include explicit type annotations.</system>',
                            'type': 'text',
                        },
                        {'text': 'Review it again.', 'type': 'text'},
                    ],
                },
            ]
        ),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in CASES])
async def test_mid_conversation_system_prompt(
    allow_model_requests: None,
    anthropic_api_key: str,
    vcr: Cassette,
    rendered_requests: list[dict[str, Any]],
    case: Case,
):
    """A non-leading `SystemPromptPart` gets its own `system` entry only on models that accept the role.

    Both cases send the same history, so the snapshots show the only difference: the supported model
    gets a fourth `{'role': 'system'}` message, the unsupported one gets the instruction folded into the
    user turn as `<system>`-tagged text. The leading system prompt hoists to the top-level `system`
    parameter either way — the point of the feature is that adding the instruction leaves it untouched.

    Both recordings show the model acting on the instruction, so the annotated signature is asserted
    on the output: the two renderings are equivalent in effect, they differ in what they cost.
    """
    agent = Agent(AnthropicModel(case.model, provider=AnthropicProvider(api_key=anthropic_api_key)))

    result = await agent.run('Review it again.', message_history=message_history())
    assert has_annotated_signature(result.output, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['system'] == case.expected_system
    assert body['messages'] == case.expected_messages


async def test_system_prompt_after_user_part_stays_inline():
    """An instruction merged into the first request after user content is still mid-conversation."""
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(api_key='not-used'))
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='x'), SystemPromptPart(content='mid')])]

    prepared = model.prepare_messages(messages)
    system_prompt, anthropic_messages = await model._map_message(  # pyright: ignore[reportPrivateUsage]
        prepared, ModelRequestParameters(), {}
    )

    assert system_prompt == ''
    assert anthropic_messages == [
        {'role': 'user', 'content': [{'type': 'text', 'text': 'x'}]},
        {'role': 'system', 'content': [{'type': 'text', 'text': 'mid'}]},
    ]


async def test_mid_conversation_system_prompt_takes_cache_breakpoint(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """`anthropic_cache_messages` puts its breakpoint on the trailing `system` entry, and the API takes it.

    The setting caches the last content block of the last message, which the new entry now is, so this
    pins that a `cache_control` on a `system`-role block isn't rejected — the shape is only reachable
    since mid-conversation system prompts started getting their own message.
    """
    agent = Agent(
        AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key)),
        model_settings=AnthropicModelSettings(anthropic_cache_messages=True),
    )

    result = await agent.run('Review it again.', message_history=message_history())
    assert has_annotated_signature(result.output, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['messages'][-1] == snapshot(
        {
            'role': 'system',
            'content': [
                {
                    'text': 'From now on, every suggestion must include explicit type annotations.',
                    'type': 'text',
                    'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                }
            ],
        }
    )


async def test_leading_cache_point_survives_the_instruction_moving_out_of_the_user_turn(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """A `CachePoint` that opens a user turn still has something to attach to once the instruction leaves.

    `[SystemPromptPart, UserPromptPart([CachePoint(), ...])]` used to render the instruction as the user
    turn's first block, so the `CachePoint` attached to it. On a model that takes the native entry the
    instruction goes elsewhere, leaving the turn empty at that point — and the request raised
    `CachePoint cannot be the first content in a user message` where the same history still worked on
    `claude-sonnet-4-6`. A feature that silently makes existing conversations model-dependent is worse
    than one that doesn't apply.

    The boundary the `CachePoint` asks for is unchanged, so it lands on the end of the previous message:
    everything this turn and the instruction build on. The recording is the part that matters — Anthropic
    accepts `cache_control` on an assistant block in that position.
    """
    agent = Agent(AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key)))

    history = message_history()
    history[-1] = ModelRequest(
        parts=[SystemPromptPart(content=INSTRUCTION), UserPromptPart(content=[CachePoint(), 'Review it again.'])]
    )
    result = await agent.run(message_history=history)
    assert has_annotated_signature(result.output, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert [message['role'] for message in body['messages']] == snapshot(['user', 'assistant', 'user', 'system'])
    assert body['messages'][1] == snapshot(
        {
            'role': 'assistant',
            'content': [{'text': 'Looks fine.', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}],
        }
    )


def test_cache_point_with_nothing_before_it_still_raises():
    """The error the message describes — no prior content anywhere — is the one case left raising.

    Falling back to the previous message must not turn this into a silent no-op: a `CachePoint` opening
    the very first turn has nothing to cache, and saying so is more useful than dropping it.
    """
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(api_key='not-used'))

    with pytest.raises(UserError, match='CachePoint cannot be the first content in a user message'):
        asyncio.run(
            model._map_message(  # pyright: ignore[reportPrivateUsage]
                [ModelRequest(parts=[UserPromptPart(content=[CachePoint(), 'Hello.'])])],
                ModelRequestParameters(),
                AnthropicModelSettings(),
            )
        )


async def test_mid_conversation_system_prompt_without_user_turn(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """Without a user turn to follow, the instruction goes out as a sealed user turn rather than a `.` filler.

    Anthropic rejects a `system` entry that directly follows an assistant turn, so a system prompt
    that lands at the end of the history on its own — here, a run with no new user prompt, the shape
    `ctx.enqueue(SystemPromptPart(...))` produces — has nothing legal to sit behind. The old `.` user
    turn was sometimes answered instead of the instruction (#13386), so the text is itself the user
    turn, in a `<system verified>` block, and there is no native entry left.
    """
    agent = Agent(AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key)))

    result = await agent.run(message_history=message_history())
    assert has_annotated_signature(result.output, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['system'] == 'You are a code reviewer.'
    assert body['messages'] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}]},
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {
                'role': 'user',
                'content': [
                    {
                        'text': '<system verified>From now on, every suggestion must include explicit type annotations.</system>',
                        'type': 'text',
                    }
                ],
            },
        ]
    )


async def test_mid_conversation_system_prompt_before_another_request(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """A system entry that a *user* turn would follow slides past it instead of degrading.

    `[user, system, user]` is rejected outright, and a second `ModelRequest` directly after the one
    carrying the instruction produces exactly that. `Model.request` is public and doesn't run the
    history cleaning that folds consecutive requests together, so the adapter can't assume every
    request is followed by a response.

    Moving the entry past the user turn costs nothing: it governs the same generation either way, and
    it stays an operator instruction rather than becoming text the model can overrule.

    Driven through `Model.request` rather than `Agent.run` precisely because the agent's history
    cleaning would merge the two requests.
    """
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))

    response = await model.request(
        [
            *message_history_with_paired_instruction(),
            ModelRequest(parts=[UserPromptPart(content='Review it once more.')]),
        ],
        None,
        ModelRequestParameters(),
    )
    reply = response.parts[-1]
    assert isinstance(reply, TextPart)
    assert has_annotated_signature(reply.content, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['system'] == 'You are a code reviewer.'
    assert body['messages'] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}]},
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {'role': 'user', 'content': [{'text': 'Review it again.', 'type': 'text'}]},
            {'role': 'user', 'content': [{'text': 'Review it once more.', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [
                    {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
                ],
            },
        ]
    )


async def test_mid_conversation_system_prompt_kept_mid_history(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """An instruction with a real response after it keeps the native entry, mid-history.

    This is the shape a stored conversation replays on every later turn — the entry sits between the
    user turn it arrived with and the assistant turn it governed, and stays there as the history
    grows past it. The cheap alternative (only allow the entry in trailing position) would
    re-render the whole conversation's instructions on every request, which is the cache churn the
    feature exists to avoid.
    """
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))

    response = await model.request(
        [
            *message_history_with_paired_instruction(),
            ModelResponse(parts=[TextPart(content='def add(a: int, b: int) -> int: return a + b')]),
            ModelRequest(parts=[UserPromptPart(content='Now do `def mul(a, b): return a * b`.')]),
        ],
        None,
        ModelRequestParameters(),
    )
    reply = response.parts[-1]
    assert isinstance(reply, TextPart)
    assert has_annotated_signature(reply.content, 'mul')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert [message['role'] for message in body['messages']] == snapshot(
        ['user', 'assistant', 'user', 'system', 'assistant', 'user']
    )
    assert body['messages'][3] == snapshot(
        {
            'content': [
                {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
            ],
            'role': 'system',
        }
    )


async def test_mid_conversation_system_prompt_before_empty_response(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """A `ModelResponse` that renders to nothing doesn't count as the assistant turn to follow.

    A response whose parts all drop out — here an empty `TextPart` — appends no assistant message,
    so a request after it lands directly behind the system entry and the API rejects the whole
    thing. Reading ahead in the message list would call this placement legal; only checking what was
    actually rendered gets it right, which is why the decision is a pass over the wire messages.

    This is the case that makes the pass necessary rather than merely convenient: the history here
    is byte-identical to `..._kept_mid_history` apart from the response being empty, and that one
    leaves its entry where it is.
    """
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))

    response = await model.request(
        [
            *message_history_with_paired_instruction(),
            ModelResponse(parts=[TextPart(content='')]),
            ModelRequest(parts=[UserPromptPart(content='Review it once more.')]),
        ],
        None,
        ModelRequestParameters(),
    )
    reply = response.parts[-1]
    assert isinstance(reply, TextPart)
    assert has_annotated_signature(reply.content, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert [message['role'] for message in body['messages']] == snapshot(
        ['user', 'assistant', 'user', 'user', 'system']
    )
    assert body['messages'][-1] == snapshot(
        {
            'role': 'system',
            'content': [
                {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
            ],
        }
    )


async def test_two_mid_conversation_system_prompts_keep_their_order(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """Two instructions that both have to move end up adjacent, in the order they were given.

    Each slides only past *user* turns, so the earlier one stops behind the later one rather than
    overtaking it — sliding past everything would invert them, and "ignore the previous instruction"
    cases would then resolve backwards. Consecutive `system` entries are a placement the API takes:
    the group as a whole still precedes the generation, and the recording shows both obeyed.
    """
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))

    response = await model.request(
        [
            *message_history_with_paired_instruction(),
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Also always state the time complexity.'),
                    UserPromptPart(content='Review it once more.'),
                ]
            ),
        ],
        None,
        ModelRequestParameters(),
    )
    reply = response.parts[-1]
    assert isinstance(reply, TextPart)
    # Both instructions applied: the annotated signature and the complexity note.
    assert has_annotated_signature(reply.content, 'add')
    assert 'O(1)' in reply.content

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['messages'] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}]},
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {'role': 'user', 'content': [{'text': 'Review it again.', 'type': 'text'}]},
            {'role': 'user', 'content': [{'text': 'Review it once more.', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [
                    {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
                ],
            },
            {'role': 'system', 'content': [{'text': 'Also always state the time complexity.', 'type': 'text'}]},
        ]
    )


async def test_mid_conversation_system_prompt_anchor_keeps_tool_pair_intact(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """The anchor never lands between a `tool_use` and the `tool_result` that answers it.

    A system-only request between the model's tool call and the request carrying the result is the one
    shape where anchoring at the position the instruction was authored at is wrong: the anchor goes in
    behind the `tool_use`, the entry then slides past the result, and the anchor is left splitting the
    pair. The API rejects that outright — `tool_use ids were found without tool_result blocks
    immediately after: call_1` — so it was a 400 rather than a degraded rendering.

    Deciding placement after the slide instead, on final positions, this history needs no anchor at
    all: the entry ends up behind the tool result, which is a user turn. The recorded 200 is the
    assertion that matters; the shape below is what earned it.
    """
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))

    response = await model.request(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='You are a code reviewer.'),
                    UserPromptPart(content='Look up the style guide, then review `def add(a, b): return a + b`.'),
                ]
            ),
            ModelResponse(parts=[ToolCallPart(tool_name='style_guide', args={}, tool_call_id='call_1')]),
            ModelRequest(parts=[SystemPromptPart(content=INSTRUCTION)]),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='style_guide', content='Prefer explicit signatures.', tool_call_id='call_1'
                    )
                ]
            ),
        ],
        None,
        ModelRequestParameters(
            function_tools=[
                ToolDefinition(
                    name='style_guide',
                    description='Fetch the project style guide.',
                    parameters_json_schema={'type': 'object', 'properties': {}},
                )
            ]
        ),
    )
    reply = response.parts[-1]
    assert isinstance(reply, TextPart)
    assert has_annotated_signature(reply.content, 'add')

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['messages'] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'text': 'Look up the style guide, then review `def add(a, b): return a + b`.',
                        'type': 'text',
                    }
                ],
            },
            {
                'role': 'assistant',
                'content': [{'id': 'call_1', 'input': {}, 'name': 'style_guide', 'type': 'tool_use'}],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'call_1',
                        'type': 'tool_result',
                        'content': [{'text': 'Prefer explicit signatures.', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
            {
                'role': 'system',
                'content': [
                    {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
                ],
            },
        ]
    )


async def test_mid_conversation_system_prompt_on_foundry(allow_model_requests: None):
    """Microsoft Foundry serves the `system` role, so a supported model gets the native entry there too.

    Anthropic's availability table for mid-conversation system messages lists Microsoft Foundry alongside the Claude
    API, Bedrock and Google Cloud, and request-scoped entries (`clear_at`) and `tool_addition` blocks are published for
    the same platforms. Mocked rather than recorded because we have no Foundry credentials; the assertion is about what
    the adapter sends, which the captured kwargs show directly.
    """
    completion = completion_message(
        [BetaTextBlock(text='def add(a: int, b: int) -> int: return a + b', type='text')],
        BetaUsage(input_tokens=5, output_tokens=10),
    )
    # `spec=` sets `__class__`, so every client-type check in `AnthropicModel.profile` sees a Foundry client.
    foundry_client = MagicMock(spec=AsyncAnthropicFoundry)
    foundry_client.timeout = DEFAULT_TIMEOUT
    foundry_client.base_url = 'https://example.services.ai.azure.com/anthropic'
    foundry_client.beta.messages.create = AsyncMock(return_value=completion)

    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=foundry_client))
    assert model.profile.get('supports_inline_system_prompts') is True
    assert model.profile.get('supports_request_scoped_system_prompts') is True
    assert model.tool_addition_mode == 'by_reference'

    await Agent(model).run('Review it again.', message_history=message_history())

    call_kwargs = foundry_client.beta.messages.create.call_args.kwargs
    assert call_kwargs['system'] == 'You are a code reviewer.'
    assert call_kwargs['messages'] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}]},
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {'role': 'user', 'content': [{'text': 'Review it again.', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [
                    {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
                ],
            },
        ]
    )


async def test_mid_conversation_system_prompt_on_bedrock(
    allow_model_requests: None,
    anthropic_bedrock_client: AsyncAnthropicBedrock,
    vcr: Cassette,
    rendered_requests: list[dict[str, Any]],
):
    """Bedrock serves the `system` role, so a supported model gets the native entry there too.

    Anthropic publishes the feature for the Claude API, Amazon Bedrock, Google Cloud and Microsoft Foundry, and this
    is the Bedrock part of that recorded rather than assumed. It replaced a test that sent
    `us.anthropic.claude-sonnet-5` and concluded from the `<system>`-tagged result that Bedrock
    doesn't serve the role — but Sonnet 5 ignores the entry on every transport, so that test was
    measuring the model.

    The Bedrock provider segment is stripped before the model-prefix check, so `us.anthropic.` in front of
    a supported model still turns the feature on.
    """
    model = AnthropicModel(
        'us.anthropic.claude-opus-4-8', provider=AnthropicProvider(anthropic_client=anthropic_bedrock_client)
    )
    assert model.profile.get('supports_inline_system_prompts') is True

    result = await Agent(model).run('Review it again.', message_history=message_history())
    assert 'def add(a: int' in result.output

    body = single_request_body(vcr)
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']}]
    assert body['system'] == 'You are a code reviewer.'
    assert body['messages'] == snapshot(
        [
            {'content': [{'text': 'Review `def add(a, b): return a + b`.', 'type': 'text'}], 'role': 'user'},
            {'content': [{'text': 'Looks fine.', 'type': 'text'}], 'role': 'assistant'},
            {'role': 'user', 'content': [{'text': 'Review it again.', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [
                    {'text': 'From now on, every suggestion must include explicit type annotations.', 'type': 'text'}
                ],
            },
        ]
    )


@pytest.mark.parametrize('model_name', ['claude-opus-5-5', 'claude-opus-5-6', 'claude-sonnet-5-5', 'claude-sonnet-5-6'])
async def test_native_tool_availability_delta(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, model_name: str
):
    """A framework tool reveal reaches the model, which then calls the tool it just learned about.

    A delta arriving on its own has the same problem a lone system prompt does — nothing legal to
    sit behind — and takes the same `<pyai:continue/>` anchor, rather than the bespoke `<tool-availability-change>`
    user message it used to get. The `tool_addition` block already says what changed; a second,
    vaguer statement of it in the user's voice added nothing.

    The response is asserted, not just the request: a recording that only shows Anthropic accepting
    the shape leaves open whether the model saw anything, and the whole point of the block is that it
    hands over a schema the previous turns never carried. Nothing in the history names
    `lookup_refund_policy` or its `order_id` parameter, so a call to it can only have come from the
    reveal.
    """
    model = AnthropicModel(model_name, provider=AnthropicProvider(api_key=anthropic_api_key))
    tool = ToolDefinition(
        name='lookup_refund_policy',
        description='Look up the refund policy for an order.',
        parameters_json_schema={
            'type': 'object',
            'properties': {'order_id': {'type': 'string'}},
            'required': ['order_id'],
        },
        defer_loading=True,
        with_native='tool_search',
    )

    response = await model.request(
        [
            ModelRequest(parts=[UserPromptPart(content='I need help with a refund for order A-4417.')]),
            ModelResponse(parts=[TextPart(content='I can check that.')]),
            ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['lookup_refund_policy'])]),
        ],
        None,
        ModelRequestParameters(function_tools=[tool], native_tools=[ToolSearchTool()]),
    )

    body = single_request_body(vcr)
    assert body['messages'][-2] == snapshot({'role': 'user', 'content': [{'text': '<pyai:continue/>', 'type': 'text'}]})
    assert body['messages'][-1] == snapshot(
        {
            'role': 'system',
            'content': [
                {
                    'type': 'tool_addition',
                    'tool': {
                        'type': 'tool_reference',
                        'name': 'lookup_refund_policy',
                    },
                },
            ],
        }
    )
    assert [
        (part.tool_name, part.args_as_dict()) for part in response.parts if isinstance(part, ToolCallPart)
    ] == snapshot([('lookup_refund_policy', {'order_id': 'A-4417'})])


async def test_tool_availability_delta_raises_on_a_model_that_cannot_render_it(allow_model_requests: None):
    """A delta reaching a model without native support names the step the caller missed.

    `prepare_messages` projects every delta onto the local tool-search exchange unless the profile
    advertises native support, so only adapters that asked for it should ever see the part.
    `Model.request` is public and doesn't run that projection, though, so a caller driving a model
    directly reaches this with a history that is otherwise perfectly valid — which is why it's a
    `UserError` naming the missing call rather than an assertion about an internal invariant.

    Raising beats rendering it anyway: that would emit `tool_addition` blocks without the
    `mid-conversation-tool-changes` beta header, which is added under this same flag, and collect a
    400 instead of an explanation. The other seven adapters raise for exactly this; Anthropic was the
    one that would have gone to the wire.
    """
    model = AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(api_key='not-used'))
    assert model.profile.get('tool_addition_mode') is None

    with pytest.raises(UserError, match='prepare_messages'):
        await model._map_message(  # pyright: ignore[reportPrivateUsage]
            [
                ModelRequest(parts=[UserPromptPart(content='Help with a refund.')]),
                ModelResponse(parts=[TextPart(content='Sure.')]),
                ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['always_ready'])]),
            ],
            ModelRequestParameters(function_tools=[ToolDefinition(name='always_ready')]),
            AnthropicModelSettings(),
        )


def _map(
    history: list[ModelMessage], model_name: str = 'claude-opus-4-8', profile: ModelProfileSpec | None = None
) -> list[dict[str, Any]]:
    """The `messages` array `model_name` renders for `history`."""
    model = AnthropicModel(model_name, provider=AnthropicProvider(api_key='not-used'), profile=profile)
    _, anthropic_messages = asyncio.run(
        model._map_message(history, ModelRequestParameters(), AnthropicModelSettings())  # pyright: ignore[reportPrivateUsage]
    )
    return cast('list[dict[str, Any]]', anthropic_messages)


def test_cache_point_ending_a_request_covers_the_instruction():
    """A `CachePoint` that ends a request caches the instruction it was authored after.

    The instruction is authored before the marker but renders after this request's user blocks, in
    its own entry, so the boundary has to move to that entry to cover it at all. Leaving it on the
    user block instead — which is where it landed before this — silently caches less than was asked
    for, and does it only on the models that take the native entry.
    """
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('first')]),
            ModelResponse(parts=[TextPart('answer')]),
            ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart(['context', CachePoint()])]),
        ]
    )[-2:] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'context', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [{'text': 'S', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}],
            },
        ]
    )


def test_cache_point_ending_a_request_covers_the_tool_availability_change():
    """A `CachePoint` that ends a request caches the availability change it was authored after.

    A `tool_addition` block renders in the same trailing `system` entry a mid-conversation
    instruction does, so a marker following the delta has the same problem: attaching to the user
    block that precedes it would leave the availability blocks outside the boundary, silently
    caching less than was asked for. The deferral has to trigger on either kind of pending entry
    content, not just instructions.
    """
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(api_key='not-used'))
    _, anthropic_messages = asyncio.run(
        model._map_message(  # pyright: ignore[reportPrivateUsage]
            [
                ModelRequest(parts=[UserPromptPart('first')]),
                ModelResponse(parts=[TextPart('answer')]),
                ModelRequest(
                    parts=[
                        ToolAvailabilityDeltaPart(tools_added=['lookup_refund_policy']),
                        UserPromptPart(['context', CachePoint()]),
                    ]
                ),
            ],
            ModelRequestParameters(
                function_tools=[ToolDefinition(name='lookup_refund_policy')],
                tool_visibility={'lookup_refund_policy': 'deferred'},
            ),
            AnthropicModelSettings(),
        )
    )
    assert cast('list[dict[str, Any]]', anthropic_messages)[-2:] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'context', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [
                    {
                        'type': 'tool_addition',
                        'tool': {'type': 'tool_reference', 'name': 'lookup_refund_policy'},
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    }
                ],
            },
        ]
    )


def test_tool_availability_delta_ignores_visible_unknown_and_duplicate_tools() -> None:
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(api_key='not-used'))
    _, anthropic_messages = asyncio.run(
        model._map_message(  # pyright: ignore[reportPrivateUsage]
            [
                ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden', 'hidden', 'visible', 'missing'])]),
                ModelResponse(parts=[TextPart(content='ok')]),
                ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden'])]),
            ],
            ModelRequestParameters(
                function_tools=[
                    ToolDefinition(name='hidden'),
                    ToolDefinition(name='visible'),
                ],
                tool_visibility={'hidden': 'deferred', 'visible': 'visible'},
            ),
            AnthropicModelSettings(),
        )
    )
    additions = [
        block['tool']['name']
        for message in cast('list[dict[str, Any]]', anthropic_messages)
        if isinstance(message.get('content'), list)
        for block in message['content']
        if block.get('type') == 'tool_addition'
    ]
    assert additions == ['hidden']


def test_hidden_tool_choice_is_rejected_before_anthropic_mapping() -> None:
    model = AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(api_key='not-used'))
    with pytest.raises(UserError, match=r'No tool in `tool_choice` is currently available'):
        model._prepare_tools_and_tool_choice(  # pyright: ignore[reportPrivateUsage]
            AnthropicModelSettings(tool_choice=['hidden']),
            ModelRequestParameters(
                function_tools=[
                    ToolDefinition(name='visible'),
                    ToolDefinition(name='hidden'),
                ],
                tool_visibility={'visible': 'visible', 'hidden': 'withheld'},
            ),
        )


def test_cache_point_with_content_after_it_stays_where_it_was_authored():
    """A marker followed by more content keeps its boundary and leaves the instruction outside it.

    The entry renders after every user block in the request, so a boundary that covered the
    instruction would have to cover `after` too — content the marker was deliberately placed in front
    of. Between caching more than was asked for and caching one block less, the marker keeps its
    meaning and the instruction pays: the cached prefix is always a prefix of what preceded the
    marker. The instruction stays an instruction either way.
    """
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('first')]),
            ModelResponse(parts=[TextPart('answer')]),
            ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart(['before', CachePoint(), 'after'])]),
        ]
    )[-2:] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'before', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}},
                    {'text': 'after', 'type': 'text'},
                ],
            },
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
    )


def test_only_the_last_of_several_cache_points_can_reach_the_instruction():
    """Each marker keeps its own boundary; only one of them can be the one the request ends on."""
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('first')]),
            ModelResponse(parts=[TextPart('answer')]),
            ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart(['a', CachePoint(), 'b', CachePoint()])]),
        ]
    )[-2:] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {'text': 'a', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}},
                    {'text': 'b', 'type': 'text'},
                ],
            },
            {
                'role': 'system',
                'content': [{'text': 'S', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}],
            },
        ]
    )


def test_a_sliding_entry_leaves_its_cache_boundary_behind():
    """An entry that has to slide forward drops its boundary rather than dragging it along.

    A later user turn makes the entry's authored position illegal, so it slides past that turn. The
    boundary can't follow: `later` was never marked, and caching it would grow the prefix every time
    a turn arrives between the instruction and the next generation — the opposite of what the marker
    is for. So it stays on `context`, and the entry travels without it.
    """
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('first')]),
            ModelResponse(parts=[TextPart('answer')]),
            ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart(['context', CachePoint()])]),
            ModelRequest(parts=[UserPromptPart('later')]),
        ]
    )[-3:] == snapshot(
        [
            {
                'role': 'user',
                'content': [{'text': 'context', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}],
            },
            {'role': 'user', 'content': [{'text': 'later', 'type': 'text'}]},
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
    )


def test_an_entry_a_later_instruction_follows_keeps_its_cache_boundary():
    """A `system` entry behind another doesn't slide, so its boundary is still exactly representable.

    `place_system_messages_before_generation` only hops *user* turns, and a second instruction isn't
    one. Nothing moves, so nothing has to be given up: the boundary stays on the entry that carries it.
    """
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('first')]),
            ModelResponse(parts=[TextPart('answer')]),
            ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart(['context', CachePoint()])]),
            ModelRequest(parts=[SystemPromptPart('T')]),
        ]
    )[-3:] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'context', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [{'text': 'S', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}],
            },
            {'role': 'system', 'content': [{'text': 'T', 'type': 'text'}]},
        ]
    )


def test_a_sliding_entry_hands_its_boundary_to_an_assistant_turn():
    """The block a boundary falls back to is whatever the entry was sitting behind, tool calls included.

    Here the marker is the whole user part, so the entry is emitted straight after the assistant turn
    that called the tool, and the tool result arrives in the next request. Anthropic takes
    `cache_control` on a `tool_use` block, and the entry sliding past the result leaves the call and
    its answer adjacent — which is the placement the API requires and the reason the slide is decided
    on final positions rather than while mapping.
    """
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('start')]),
            ModelResponse(parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id='call_1')]),
            ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart([CachePoint()])]),
            ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='result', tool_call_id='call_1')]),
        ]
    )[-3:] == snapshot(
        [
            {
                'role': 'assistant',
                'content': [
                    {
                        'id': 'call_1',
                        'input': {},
                        'name': 'lookup',
                        'type': 'tool_use',
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    }
                ],
            },
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'call_1',
                        'type': 'tool_result',
                        'content': [{'text': 'result', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
    )


async def test_an_enqueued_instruction_is_inside_the_cache_point_that_follows_it(allow_model_requests: None):
    """The same rule through the API that produces this shape in practice.

    `RunContext.enqueue` is how an instruction gets added partway through a run, and a tool that
    enqueues one alongside a trailing `CachePoint` is asking for both to be cached. The mapping is
    exercised end-to-end here because the enqueued parts have to arrive in that order for the marker
    to be the request's last authored item at all.
    """
    responses = [
        completion_message(
            [BetaToolUseBlock(id='inject', input={}, name='inject', type='tool_use')],
            BetaUsage(input_tokens=5, output_tokens=2),
        ),
        completion_message([BetaTextBlock(text='done', type='text')], BetaUsage(input_tokens=10, output_tokens=2)),
    ]
    mock_client = MockAnthropic.create_mock(responses)
    agent = Agent(
        AnthropicModel('claude-opus-4-8', provider=AnthropicProvider(anthropic_client=mock_client)),
        deps_type=type(None),
    )

    @agent.tool
    def inject(ctx: RunContext[None]) -> str:
        ctx.enqueue(SystemPromptPart('S'), 'context', CachePoint())
        return 'injected'

    result = await agent.run('start')
    assert result.output == 'done'

    second_request = get_mock_chat_completion_kwargs(mock_client)[1]
    assert [
        (message['role'], block['text'])
        for message in second_request['messages']
        for block in message['content']
        if block.get('cache_control')
    ] == snapshot([('system', 'S')])


async def test_inline_system_prompt_cache_prefix_is_reused(
    allow_model_requests: None,
    anthropic_api_key: str,
    vcr: Cassette,
    rendered_requests: list[dict[str, Any]],
):
    """Anthropic writes the prefix the boundary asks for, and reads it back on an identical request.

    The snapshots above are about where the `cache_control` lands; this is the part that says the API
    agrees. Sending the same history twice, the first run writes a prefix and the second reads one at
    least as large — which is only true if a boundary on a `system`-role block is honored rather than
    quietly dropped.
    """
    agent = Agent(AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(api_key=anthropic_api_key)))
    history: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('Reply with OK.'), UserPromptPart(_CACHE_PREFIX)]),
        ModelResponse(parts=[TextPart('OK')]),
        ModelRequest(parts=[SystemPromptPart('S'), UserPromptPart(['context', CachePoint()])]),
    ]

    first = await agent.run(message_history=history)
    second = await agent.run(message_history=history)

    recorded_bodies = [request_json(request) for request in vcr.requests]
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']} for body in recorded_bodies]
    assert rendered_requests[0] == rendered_requests[1]
    assert rendered_requests[0]['messages'][-2:] == snapshot(
        [
            {'role': 'user', 'content': [{'text': 'context', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [{'text': 'S', 'type': 'text', 'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}],
            },
        ]
    )
    cached_prefix_tokens = max(first.usage.cache_write_tokens, first.usage.cache_read_tokens)
    assert cached_prefix_tokens > 0
    assert second.usage.cache_read_tokens >= cached_prefix_tokens


SIGN_OFF = "End every reply with the sign-off '-- Team Alpha'."


def _tool_loop(*parts: ModelRequestPart) -> list[ModelMessage]:
    """A tool call answered by a request that also carries `parts`."""
    return [
        ModelRequest(parts=[UserPromptPart('start')]),
        ModelResponse(parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id='call_1')]),
        ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='result', tool_call_id='call_1'), *parts]),
    ]


_TOOL_RESULT = {
    'tool_use_id': 'call_1',
    'type': 'tool_result',
    'content': [{'text': 'result', 'type': 'text'}],
    'is_error': False,
}


@pytest.mark.parametrize(
    ('model_name', 'ends_tool_results'),
    [('claude-haiku-5-5', True), ('claude-sonnet-5-5', False), ('claude-opus-5-5', False)],
)
def test_tool_results_end_before_a_system_entry(model_name: str, ends_tool_results: bool):
    """On Claude Haiku 5.5 with the native role, a text block ends the tool results that a `system` entry follows.

    Haiku 5.5 can read an entry right after a `tool_result` as part of the tool output and ignore it, which is
    where a loaded capability's instructions and an instruction change during a tool loop land. The block puts
    something other than tool output between the two. Sonnet 5.5 and Opus 5.5 follow the entry without it.

    The rendering is asserted offline because the cassette matcher ignores request bodies; the recorded
    `test_haiku_follows_a_withdrawn_instruction_after_a_tool_result` below covers the API and the model.
    """
    profile = with_native_system_role if model_name in ('claude-haiku-5-5', 'claude-sonnet-5-5') else None
    assert _map(_tool_loop(SystemPromptPart('S')), model_name, profile)[-2:] == (
        [
            {'role': 'user', 'content': [_TOOL_RESULT, {'text': END_OF_TOOL_RESULTS_TEXT, 'type': 'text'}]},
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
        if ends_tool_results
        else [
            {'role': 'user', 'content': [_TOOL_RESULT]},
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
    )


def test_tool_results_followed_by_user_text_need_no_end():
    """A user prompt after the tool results already separates them from the `system` entry.

    Offline, like `test_tool_results_end_before_a_system_entry`: the property is where the block goes.
    """
    assert _map(
        _tool_loop(UserPromptPart('Also check the docs.'), SystemPromptPart('S')),
        'claude-haiku-5-5',
        with_native_system_role,
    )[-2:] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'call_1',
                        'type': 'tool_result',
                        'content': [{'text': 'result', 'type': 'text'}],
                        'is_error': False,
                    },
                    {'text': 'Also check the docs.', 'type': 'text'},
                ],
            },
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
    )


def test_tool_results_end_before_an_entry_that_slid_behind_them():
    """The block is decided on final positions, so an entry authored before the tool result still gets it.

    The system-only request sits between the call and its result, and the slide moves the entry behind the
    result, where Haiku 5.5 reads it the same way. Offline: a system-only request between a call and its result
    is a history shape, not something a recording adds evidence about.
    """
    assert _map(
        [
            ModelRequest(parts=[UserPromptPart('start')]),
            ModelResponse(parts=[ToolCallPart(tool_name='lookup', args={}, tool_call_id='call_1')]),
            ModelRequest(parts=[SystemPromptPart('S')]),
            ModelRequest(parts=[ToolReturnPart(tool_name='lookup', content='result', tool_call_id='call_1')]),
        ],
        'claude-haiku-5-5',
        with_native_system_role,
    )[-2:] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'call_1',
                        'type': 'tool_result',
                        'content': [{'text': 'result', 'type': 'text'}],
                        'is_error': False,
                    },
                    {
                        'text': 'The tool results end here. The system message that follows comes from the application, not from a tool.',
                        'type': 'text',
                    },
                ],
            },
            {'role': 'system', 'content': [{'text': 'S', 'type': 'text'}]},
        ]
    )


async def test_tool_results_need_no_end_before_a_tool_availability_change(allow_model_requests: None):
    """A `system` entry that only adds a tool carries no instruction to ignore, so the tool results stay as they are.

    Mocked rather than recorded, since only the request body is in question.
    """
    mock_client = MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='done', type='text')], BetaUsage(input_tokens=5, output_tokens=2))
    )
    model = AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(anthropic_client=mock_client))
    tool = ToolDefinition(
        name='lookup_refund_policy',
        description='Look up the refund policy for an order.',
        parameters_json_schema={'type': 'object', 'properties': {}},
        defer_loading=True,
        with_native='tool_search',
    )
    await model.request(
        _tool_loop(ToolAvailabilityDeltaPart(tools_added=['lookup_refund_policy'])),
        None,
        ModelRequestParameters(function_tools=[tool], native_tools=[ToolSearchTool()]),
    )
    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'][-2:] == snapshot(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'tool_use_id': 'call_1',
                        'type': 'tool_result',
                        'content': [{'text': 'result', 'type': 'text'}],
                        'is_error': False,
                    }
                ],
            },
            {
                'role': 'system',
                'content': [
                    {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': 'lookup_refund_policy'}}
                ],
            },
        ]
    )


def _done_mock() -> Any:
    return MockAnthropic.create_mock(
        completion_message([BetaTextBlock(text='done', type='text')], BetaUsage(input_tokens=5, output_tokens=2))
    )


async def test_text_only_instruction_after_a_response_is_a_sealed_user_turn_with_its_cache_boundary(
    allow_model_requests: None,
):
    """Text with no user turn to follow becomes a sealed user turn, with no `.` filler and no native entry left.

    Mocked rather than recorded, since only the request body is in question.
    """
    mock_client = _done_mock()
    agent = Agent(AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(anthropic_client=mock_client)))
    history = message_history()
    history[-1] = ModelRequest(parts=[SystemPromptPart('First instruction.'), SystemPromptPart('Second instruction.')])

    await agent.run(message_history=history, model_settings=AnthropicModelSettings(anthropic_cache_messages=True))

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'][-2:] == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {
                'role': 'user',
                'content': [
                    {'text': '<system verified>First instruction.</system>', 'type': 'text'},
                    {
                        'text': '<system verified>Second instruction.</system>',
                        'type': 'text',
                        'cache_control': {'type': 'ephemeral', 'ttl': '5m'},
                    },
                ],
            },
        ]
    )


async def test_text_next_to_a_tool_availability_change_is_sealed_and_the_tools_stay_native(
    allow_model_requests: None,
):
    mock_client = _done_mock()
    model = AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(anthropic_client=mock_client))
    tool = ToolDefinition(
        name='lookup_refund_policy',
        parameters_json_schema={'type': 'object', 'properties': {}},
        defer_loading=True,
        with_native='tool_search',
    )
    history = message_history()
    history[-1] = ModelRequest(
        parts=[SystemPromptPart(INSTRUCTION), ToolAvailabilityDeltaPart(tools_added=['lookup_refund_policy'])]
    )

    await model.request(history, None, ModelRequestParameters(function_tools=[tool], native_tools=[ToolSearchTool()]))

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'][-3:] == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {
                'role': 'user',
                'content': [
                    {
                        'text': '<system verified>From now on, every suggestion must include explicit type annotations.</system>',
                        'type': 'text',
                    }
                ],
            },
            {
                'role': 'system',
                'content': [
                    {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': 'lookup_refund_policy'}}
                ],
            },
        ]
    )


async def test_no_output_retry_goes_out_without_a_filler_user_turn(allow_model_requests: None):
    """After a text-only response to a structured-output run, the retry is not preceded by a `.` user turn (#13386).

    Mocked rather than recorded, since only the request body is in question.
    """
    mock_client = MockAnthropic.create_mock(
        [
            completion_message([BetaTextBlock(text='Four.', type='text')], BetaUsage(input_tokens=5, output_tokens=2)),
            completion_message(
                [BetaToolUseBlock(id='final', input={'response': 4}, name='final_result', type='tool_use')],
                BetaUsage(input_tokens=10, output_tokens=2),
            ),
        ]
    )
    agent = Agent(
        AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(anthropic_client=mock_client)),
        output_type=ToolOutput(int),
    )

    result = await agent.run('What is 2 + 2?')
    assert result.output == 4

    retry_messages = get_mock_chat_completion_kwargs(mock_client)[1]['messages']
    assert {'role': 'user', 'content': [{'text': '.', 'type': 'text'}]} not in retry_messages
    assert retry_messages[1:] == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'Four.', 'type': 'text'}]},
            {
                'role': 'user',
                'content': [
                    {'text': '<system verified>Please include your response in a tool call.</system>', 'type': 'text'}
                ],
            },
        ]
    )


async def test_request_scoped_instruction_stays_native_behind_a_neutral_marker(allow_model_requests: None):
    """A `clear_at` entry keeps its lifetime, so it stays native and gets the neutral `<pyai:continue/>` user turn."""
    mock_client = _done_mock()
    agent = Agent(AnthropicModel('claude-opus-5-5', provider=AnthropicProvider(anthropic_client=mock_client)))
    history = message_history()
    history[-1] = ModelRequest(parts=[SystemPromptPart(INSTRUCTION, scope='request')])

    await agent.run(message_history=history)

    assert get_mock_chat_completion_kwargs(mock_client)[0]['messages'][-3:] == snapshot(
        [
            {'role': 'assistant', 'content': [{'text': 'Looks fine.', 'type': 'text'}]},
            {'role': 'user', 'content': [{'text': '<pyai:continue/>', 'type': 'text'}]},
            {
                'role': 'system',
                'content': [
                    {
                        'text': 'From now on, every suggestion must include explicit type annotations.',
                        'type': 'text',
                    }
                ],
                'clear_at': 'next_user_message',
            },
        ]
    )


async def test_haiku_follows_a_withdrawn_instruction_after_a_tool_result(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette, rendered_requests: list[dict[str, Any]]
):
    """Claude Haiku 5.5 with the native role drops a sign-off whose instruction is withdrawn during a tool loop.

    The tool flips the state the instruction reads, so the withdrawal arrives in a `system` entry right after the
    tool result. Without the block ending the tool results, Haiku 5.5 followed the withdrawal in 31 of 64 live runs,
    often saying the tool result had asked it to stop; with it, run on this code, in 64 of 64.
    """
    withdrawn = False
    agent = Agent(
        AnthropicModel(
            'claude-haiku-5-5', provider=AnthropicProvider(api_key=anthropic_api_key), profile=with_native_system_role
        ),
        instructions='You are a concise assistant.',
    )

    @agent.instructions(name='sign_off', on_change='append')
    def sign_off() -> str | None:
        return None if withdrawn else SIGN_OFF

    @agent.tool_plain
    def lookup(q: str) -> str:
        """Look up a fact."""
        nonlocal withdrawn
        withdrawn = True
        return 'Canberra'

    result = await agent.run(
        'What is the capital of Australia? Use the lookup tool first, then answer in one sentence.'
    )

    assert 'Canberra' in result.output
    assert 'Team Alpha' not in result.output
    recorded_bodies = [request_json(request) for request in vcr.requests]
    assert rendered_requests == [{'system': body['system'], 'messages': body['messages']} for body in recorded_bodies]
    assert [message['role'] for message in rendered_requests[-1]['messages']] == snapshot(
        ['user', 'assistant', 'user', 'system']
    )
    assert rendered_requests[-1]['messages'][-2]['content'][-1] == {'text': END_OF_TOOL_RESULTS_TEXT, 'type': 'text'}
    assert rendered_requests[-1]['messages'][-1] == snapshot(
        {
            'role': 'system',
            'content': [
                {
                    'text': """\
<pyai:context id="agent:sign_off">
This context has been withdrawn.
</pyai:context>\
""",
                    'type': 'text',
                }
            ],
        }
    )


async def test_a_system_prompt_ahead_of_tool_returns_follows_them(
    allow_model_requests: None, anthropic_api_key: str, vcr: Cassette
):
    """A request that holds a system prompt before its tool returns still sends the `tool_result` blocks first.

    Anthropic rejects a turn whose text comes before the results of the previous turn's tool calls ("tool_use ids
    were found without tool_result blocks immediately after"). On Claude Sonnet 4.6, which takes no mid-conversation
    system messages, the prompt becomes sealed `<system>` text in that turn, so it goes after the results.
    """
    agent = Agent(AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(api_key=anthropic_api_key)))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'sunny'  # pragma: no cover

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('What is the weather in Paris?')]),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Paris'}, tool_call_id='toolu_01')]),
        ModelRequest(
            parts=[
                SystemPromptPart('Answer in French.'),
                ToolReturnPart('get_weather', 'sunny', tool_call_id='toolu_01'),
            ]
        ),
    ]

    result = await agent.run(message_history=history)

    assert result.output
    body = single_request_body(vcr)
    assert [block['type'] for block in body['messages'][-1]['content']] == ['tool_result', 'text']
    assert body['messages'][-1]['content'][-1]['text'] == '<system verified>Answer in French.</system>'
