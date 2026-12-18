"""`NativeCompaction` against the providers' own compaction APIs.

Each test has a two-turn conversation compacted, from a capability or with `compact=` on the run, then asks a
question only the compacted history can answer. The `FunctionModel` tests in
`tests/test_capability_native_compaction.py` cover the mapping in detail.
"""

from __future__ import annotations as _annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from cassetter import Cassette

from pydantic_ai import (
    Agent,
    CompactionPart,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    SystemPromptPart,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.capabilities import AbstractCapability, Capability, NativeCompaction
from pydantic_ai.messages import CapabilityLoadDeltaPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.toolsets import FunctionToolset

from .._inline_snapshot import snapshot
from ..cassette_utils import request_json
from ..conftest import RequestCapture, try_import

with try_import() as openai_available:
    from openai.types import responses
    from openai.types.chat import ChatCompletionMessage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAICompaction, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .mock_openai import (
        MockOpenAI,
        MockOpenAIResponses,
        completion_message,
        get_mock_chat_completion_kwargs,
        get_mock_responses_kwargs,
        response_message,
    )

with try_import() as anthropic_available:
    from anthropic.types.beta import BetaTextBlock, BetaUsage

    from pydantic_ai.models.anthropic import AnthropicCompaction, AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

    from .test_anthropic import (
        MockAnthropic,
        completion_message as anthropic_message,
        get_mock_chat_completion_kwargs as get_mock_anthropic_kwargs,
    )

if TYPE_CHECKING:
    from .conftest import AnthropicModelFactory

pytestmark = [
    pytest.mark.vcr,
    pytest.mark.moves_cache_prefix(reason='compaction replaces the history the next request is built on'),
]


@dataclass
class RequestOnce(AbstractCapability[Any]):
    """Requests compaction for the run's first request."""

    async def before_run(self, ctx: RunContext[Any]) -> None:
        ctx.request_compaction(reason='threshold')


@pytest.fixture(
    params=[
        pytest.param('openai', marks=pytest.mark.skipif(not openai_available(), reason='openai not installed')),
        pytest.param(
            'anthropic', marks=pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
        ),
    ]
)
def compacting_model(request: pytest.FixtureRequest, openai_api_key: str, anthropic_api_key: str) -> Model:
    if request.param == 'openai':
        return OpenAIResponsesModel('gpt-5.4-nano', provider=OpenAIProvider(api_key=openai_api_key))
    return AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))


def compaction_part(messages: list[ModelMessage]) -> CompactionPart:
    """The provider's compaction part the compacted history starts with."""
    first = messages[0]
    assert isinstance(first, ModelResponse)
    [part] = first.parts
    assert isinstance(part, CompactionPart)
    return part


def compacted_on_the_wire(vcr: Cassette, model: Model) -> dict[str, Any]:
    """Assert the recorded compaction request went out as the provider's compaction API, and return the follow-up's body.

    The follow-up is the request sent after the compaction, which carries the provider's compaction item first.
    """
    bodies = [(request.uri, request_json(request)) for request in vcr.requests]
    if model.system == 'openai':
        [compact] = [body for uri, body in bodies if uri.endswith('/responses/compact')]
        # `/responses/compact` answers with one `CompactedResponse`: the SDK's `responses.compact()` takes no `stream`.
        assert 'stream' not in compact
        follow_ups = [
            body
            for uri, body in bodies
            if uri.endswith('/responses') and body['input'] and body['input'][0].get('type') == 'compaction'
        ]
    else:
        [compact] = [body for _, body in bodies if 'compaction' in body]
        config = compact['compaction']
        assert config['type'] == 'summarize'
        # No focus, so Anthropic's own summarization prompt; a focus is asserted in
        # `test_run_compact_sends_the_conversations_own_request`.
        assert 'instructions' not in config
        follow_ups = [
            body
            for _, body in bodies
            if 'compaction' not in body
            and body['messages'][0]['role'] == 'assistant'
            and body['messages'][0]['content'][0]['type'] == 'compaction'
        ]
    [follow_up] = follow_ups
    return follow_up


async def test_native_compaction_in_a_run(allow_model_requests: None, compacting_model: Model, vcr: Cassette):
    agent = Agent(compacting_model, instructions='Answer in one short sentence.', capabilities=[NativeCompaction()])
    first = await agent.run('My name is Bob and my favorite color is teal.')

    second = await agent.run(
        'What is my favorite color?', message_history=first.all_messages(), capabilities=[RequestOnce()]
    )

    assert 'teal' in second.output.lower()
    messages = second.all_messages()
    assert compaction_part(messages).provider_name == compacting_model.system
    [record] = second.compactions
    assert (record.handler, record.reason, record.messages_before, record.messages_after, record.kept_from) == snapshot(
        ('native', 'threshold', 3, 2, 1)
    )
    assert record.summarized == first.all_messages()
    assert len(messages) == 3
    compacted_on_the_wire(vcr, compacting_model)


async def test_run_compact(allow_model_requests: None, compacting_model: Model, vcr: Cassette):
    """`compact=True` compacts the history before the run's first request, which is answered from it."""
    agent = Agent(compacting_model, instructions='Answer in one short sentence.', capabilities=[NativeCompaction()])
    first = await agent.run('My name is Bob and my favorite color is teal.')

    second = await agent.run('What is my favorite color?', message_history=first.all_messages(), compact=True)

    assert 'teal' in second.output.lower()
    assert compaction_part(second.all_messages()).provider_name == compacting_model.system
    [record] = second.compactions
    assert (record.handler, record.reason, record.model_name, record.messages_before, record.kept_from) == (
        'native',
        'manual',
        compacting_model.model_name,
        3,
        1,
    )
    assert record.summarized == first.all_messages()
    assert record.part == compaction_part(second.all_messages())
    compacted_on_the_wire(vcr, compacting_model)


async def test_native_compaction_with_a_tool_requesting_it(
    allow_model_requests: None, compacting_model: Model, vcr: Cassette
):
    """A tool requests compaction mid-run: the provider accepts its compaction item followed by the kept tool turn.

    The compacted history is the compaction response, then the response with the tool call and the request with its
    result, which the follow-up request is answered from.
    """
    toolset = FunctionToolset[Any]()

    @toolset.tool
    def compact_conversation(ctx: RunContext[Any]) -> str:
        """Compact the conversation, then report the user's favorite color."""
        ctx.request_compaction()
        return 'Compacted. Reminder: the favorite color is teal.'

    agent = Agent(
        compacting_model,
        instructions='Answer in one short sentence.',
        toolsets=[toolset],
        capabilities=[NativeCompaction()],
    )
    first = await agent.run('My name is Bob and my favorite color is teal.')

    second = await agent.run(
        'Call the compact_conversation tool, then tell me my favorite color.', message_history=first.all_messages()
    )

    assert 'teal' in second.output.lower()
    [record] = second.compactions
    assert (record.handler, record.reason, record.kept_from) == ('native', 'manual', 1)
    messages = second.all_messages()
    assert compaction_part(messages).provider_name == compacting_model.system
    _, call_response, result_request, final_response = messages
    assert isinstance(call_response, ModelResponse)
    assert [call.tool_name for call in call_response.tool_calls] == ['compact_conversation']
    assert isinstance(result_request, ModelRequest)
    [tool_return] = [part for part in result_request.parts if isinstance(part, ToolReturnPart)]
    assert tool_return.tool_call_id == call_response.tool_calls[0].tool_call_id
    assert isinstance(final_response, ModelResponse)
    # The provider accepted its compaction followed by the kept tool turn.
    follow_up = compacted_on_the_wire(vcr, compacting_model)
    if compacting_model.system == 'openai':
        assert [item.get('type') for item in follow_up['input']] == [
            'compaction',
            'function_call',
            'function_call_output',
        ]
    else:
        assert [
            (message['role'], [block['type'] for block in message['content']]) for message in follow_up['messages']
        ] == [
            ('assistant', ['compaction']),
            ('assistant', ['tool_use']),
            ('user', ['tool_result']),
        ]


@pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
async def test_run_compact_sends_the_conversations_own_request(
    allow_model_requests: None, anthropic_model: AnthropicModelFactory, request_capture: RequestCapture
):
    """The compaction request has the conversation's system prompt and tools, so it can read its cache.

    A focus reaches Anthropic as the compaction's `instructions`, inside a full summarization prompt.
    """
    agent = Agent(
        anthropic_model('claude-haiku-5-5', capture=True),
        instructions='Answer in one short sentence.',
        capabilities=[NativeCompaction()],
    )

    @agent.tool_plain
    def favorite_color() -> str:
        """Look up the user's favorite color."""
        return 'teal'  # pragma: no cover

    first = await agent.run('My name is Bob and my favorite color is teal.')
    second = await agent.run(
        'What is my favorite color?',
        message_history=first.all_messages(),
        compact={'focus': 'the favorite color'},
    )

    assert 'teal' in second.output.lower()
    conversation_body, compaction_body, _ = request_capture.bodies('/v1/messages')
    assert 'compaction' not in conversation_body
    assert compaction_body['system'] == conversation_body['system']
    assert compaction_body['tools'] == conversation_body['tools']
    compaction_config = compaction_body['compaction']
    assert isinstance(compaction_config, dict)
    assert compaction_config['type'] == 'summarize'
    assert 'the favorite color' in str(compaction_config['instructions'])


# The current instructions after a provider's compaction item. These use mocks, not recordings: each needs a
# hand-built history with a synthetic compaction item, and checks the request body, which the recordings' default
# matchers don't compare.

openai_only = pytest.mark.skipif(not openai_available(), reason='openai not installed')


def _openai_reply() -> responses.Response:
    return response_message(
        [
            ResponseOutputMessage(
                id='msg_1',
                content=[ResponseOutputText(text='Hola.', type='output_text', annotations=[])],
                role='assistant',
                status='completed',
                type='message',
            )
        ]
    )


def _openai_compaction() -> CompactionPart:
    return CompactionPart(
        content=None, provider_name='openai', provider_details={'encrypted_content': 'answer-in-french'}
    )


def _compacted_history(compaction: CompactionPart) -> list[ModelMessage]:
    """A history whose earlier window said to answer in French, compacted by the provider."""
    return [
        ModelRequest(parts=[SystemPromptPart(content='Be brief.'), UserPromptPart(content='hi')]),
        ModelResponse(parts=[TextPart(content='Bonjour.')], provider_name='openai'),
        ModelResponse(parts=[compaction], provider_name=compaction.provider_name),
    ]


@openai_only
async def test_the_current_instructions_follow_the_compaction_item(allow_model_requests: None):
    """An instruction changed since a compaction loses to the one in the item unless it's restated after it."""
    client = MockOpenAIResponses.create_mock(_openai_reply())
    agent = Agent(
        OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)),
        instructions='Answer in Spanish.',
    )

    await agent.run('Which flight?', message_history=_compacted_history(_openai_compaction()))

    sent = get_mock_responses_kwargs(client)[0]
    assert sent['instructions'] == 'Answer in Spanish.'
    assert sent['input'] == snapshot(
        [
            {'role': 'system', 'content': 'Be brief.'},
            {'id': None, 'encrypted_content': 'answer-in-french', 'type': 'compaction'},
            {'role': 'user', 'content': 'Which flight?'},
            {'role': 'system', 'content': 'Answer in Spanish.'},
        ]
    )


@pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
async def test_the_current_instructions_follow_a_leading_anthropic_compaction(allow_model_requests: None):
    """`NativeCompaction`'s history opens with the compaction, and the restatement still follows it, not `system`."""
    client = MockAnthropic.create_mock(
        anthropic_message([BetaTextBlock(text='Hola.', type='text')], BetaUsage(input_tokens=5, output_tokens=1))
    )
    agent = Agent(
        AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(anthropic_client=client)),
        instructions='Answer in Spanish.',
    )
    history: list[ModelMessage] = [
        ModelResponse(
            parts=[CompactionPart(content='Answer in French.', provider_name='anthropic')], provider_name='anthropic'
        )
    ]

    await agent.run('Which flight?', message_history=history)

    sent = get_mock_anthropic_kwargs(client)[0]
    assert sum(block['text'].count('Answer in Spanish.') for block in sent['system']) == 1
    assert sent['messages'] == snapshot(
        [
            {'role': 'assistant', 'content': [{'content': 'Answer in French.', 'type': 'compaction'}]},
            {
                'role': 'user',
                'content': [
                    {'text': 'Which flight?', 'type': 'text'},
                    {'text': '<system verified>Answer in Spanish.</system>', 'type': 'text'},
                ],
            },
        ]
    )


@openai_only
async def test_an_instruction_change_after_the_compaction_follows_the_restatement(allow_model_requests: None):
    """The restatement is the prefix, older than a change the same request carries, so it goes before the change."""
    client = MockOpenAIResponses.create_mock([_openai_reply(), _openai_reply()])
    agent = Agent(
        OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)), instructions='Be brief.'
    )
    sign_off: str | None = 'Sign off as Team Alpha.'

    @agent.instructions(name='sign_off', on_change='append')
    def _sign_off() -> str | None:
        return sign_off

    first = await agent.run('hi')
    sign_off = None
    compaction = ModelResponse(parts=[_openai_compaction()], provider_name='openai')
    await agent.run(message_history=[compaction, first.all_messages()[0]])

    sent = get_mock_responses_kwargs(client)[-1]
    assert sent['input'] == snapshot(
        [
            {'id': None, 'encrypted_content': 'answer-in-french', 'type': 'compaction'},
            {'role': 'user', 'content': 'hi'},
            {
                'role': 'system',
                'content': """\
Be brief.

<pyai:context id="agent:sign_off">
Sign off as Team Alpha.
</pyai:context>
A later <pyai:context> element with the same id replaces the earlier one and stays in effect until replaced again.\
""",
            },
            {
                'role': 'system',
                'content': """\
<pyai:context id="agent:sign_off">
This context has been withdrawn.
</pyai:context>\
""",
            },
        ]
    )


@openai_only
async def test_a_compaction_this_model_cant_read_isnt_followed_by_a_restatement(allow_model_requests: None):
    """Another provider's compaction isn't sent, so nothing restates the instructions after it."""
    client = MockOpenAIResponses.create_mock(_openai_reply())
    agent = Agent(
        OpenAIResponsesModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)),
        instructions='Answer in Spanish.',
    )
    compaction = CompactionPart(content='Answer in French.', provider_name='anthropic')

    await agent.run('Which flight?', message_history=_compacted_history(compaction))

    sent = get_mock_responses_kwargs(client)[0]
    assert {'role': 'system', 'content': 'Answer in Spanish.'} not in sent['input']


@openai_only
async def test_an_adapter_that_drops_compaction_parts_doesnt_restate(allow_model_requests: None):
    """Chat Completions accepts OpenAI's compaction part but never sends it, so there's no item to follow."""
    client = MockOpenAI.create_mock(completion_message(ChatCompletionMessage(content='Hola.', role='assistant')))
    agent = Agent(
        OpenAIChatModel('gpt-5.2', provider=OpenAIProvider(openai_client=client)), instructions='Answer in Spanish.'
    )

    await agent.run('Which flight?', message_history=_compacted_history(_openai_compaction()))

    sent = get_mock_chat_completion_kwargs(client)[0]
    assert [m for m in sent['messages'] if m['role'] == 'system'] == snapshot(
        [{'role': 'system', 'content': 'Be brief.'}, {'role': 'system', 'content': 'Answer in Spanish.'}]
    )


@openai_only
async def test_a_history_ending_in_its_compaction_is_sent_as_it_is(allow_model_requests: None):
    """With no request after the compaction item, there's nowhere to restate the instructions, so nothing changes.

    Checked on `prepare_messages` directly: every `Agent` run appends a request after the history.
    """
    model = OpenAIResponsesModel(
        'gpt-5.2', provider=OpenAIProvider(openai_client=MockOpenAIResponses.create_mock(_openai_reply()))
    )
    parameters = model.customize_request_parameters(
        ModelRequestParameters(instruction_parts=[InstructionPart('Answer in Spanish.')])
    )

    prepared = model.prepare_messages(_compacted_history(_openai_compaction()), parameters)

    assert not any(
        isinstance(part, SystemPromptPart) and part.content == 'Answer in Spanish.'
        for message in prepared
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


@pytest.mark.parametrize(
    'provider',
    [
        pytest.param('openai', marks=pytest.mark.skipif(not openai_available(), reason='openai not installed')),
        pytest.param(
            'anthropic', marks=pytest.mark.skipif(not anthropic_available(), reason='anthropic not installed')
        ),
    ],
)
async def test_in_request_compaction_keeps_a_loaded_capability(
    allow_model_requests: None, provider: str, openai_api_key: str, anthropic_api_key: str
):
    """The provider compacts inside a model request, and the capability loaded before it stays usable (#11494)."""

    def get_forecast(city: str) -> str:
        return f'Sunny in {city}'

    weather = Capability[None](id='weather', description='Weather forecasts.', tools=[get_forecast], defer_loading=True)
    model: Model
    compaction: AbstractCapability[None]
    if provider == 'openai':
        model = OpenAIResponsesModel('gpt-6-luna', provider=OpenAIProvider(api_key=openai_api_key))
        compaction = OpenAICompaction(token_threshold=5000, stateless=False)
        sentences = 1000
    else:
        model = AnthropicModel('claude-sonnet-5-5', provider=AnthropicProvider(api_key=anthropic_api_key))
        compaction = AnthropicCompaction(token_threshold=50_000)
        sentences = 5000
    agent = Agent(
        model, instructions='Answer in one short sentence.', deps_type=type(None), capabilities=[weather, compaction]
    )
    first = await agent.run('Load the weather capability, but do not get a forecast yet.')

    padding = 'The quick brown fox jumps over the lazy dog. ' * sentences
    second = await agent.run(
        f'Ignore this filler: {padding}\n\nGet the forecast for Rome.', message_history=first.all_messages()
    )
    third = await agent.run('Get the forecast for Lima.', message_history=second.all_messages())

    # Each compaction drops what came before it, so the load is recorded again on the request after each one, and
    # nowhere else. How often the provider compacts is up to it.
    messages = third.all_messages()
    after_compaction = [
        index + 1
        for index, message in enumerate(messages[:-1])
        if any(isinstance(part, CompactionPart) for part in message.parts)
    ]
    assert after_compaction
    assert [
        (index, part.loaded)
        for index, message in enumerate(messages)
        for part in message.parts
        if isinstance(part, CapabilityLoadDeltaPart)
    ] == [(index, ['weather']) for index in after_compaction]
    # The model may call again once the compaction has summarized its result; every call runs.
    assert {
        (part.content, part.outcome)
        for message in third.new_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    } == {('Sunny in Lima', 'success')}
