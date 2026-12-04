"""C2 at the wire: nothing below `'operator'` lands in a system or developer field of a provider's built request.

The sink check in `Model.prepare_messages` looks at `SystemPromptPart`s. This test looks at what each adapter builds
from them: one conversation holds the text of an `'operator'`, a `'user'` and a `'none'` capability, as static and
changed instructions, a tool's `ToolReturn.content`, and the parts a tool enqueues, each under its own marker. Every
provider maps that history to its request body, and the markers below `'operator'` must stay out of each system or
developer field (`instructions`, `system`, `system_instruction`, a `system` or `developer` role) while the
`'operator'` ones show up there.

Not VCR tests: a cassette's matcher doesn't read the request body, and nothing is sent. Every provider is built the
same way: `Model.request` runs against its SDK's client (the real one, or for Anthropic and xAI a stub standing in for it),
whose sending method raises its arguments instead of sending them (Bedrock's `request` reads `converse_stream`). The body is the one the SDK would get, with the system placement, roles and
tool definitions in the provider's own wire shape, so the tool-definition check below covers all eleven providers.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

import pydantic_core
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    DataCapabilityPart,
    InstructionCapabilityPart,
    InstructionDeltaPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    OperatorText,
    TextPart,
    ToolCallPart,
    ToolResultSource,
    ToolReturn,
    UserPromptPart,
    UserSource,
    repair_messages,
)
from pydantic_ai.models import Model, ModelRequestParameters, override_allow_model_requests
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile

from .conftest import try_import
from .function_model_prefix import (
    INSTRUCTIONS_CHANGE_MID_RUN,
    _Captured,  # pyright: ignore[reportPrivateUsage]
    _CapturingAnthropicClient,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)

with try_import() as openai_imports_successful:
    from openai import AsyncOpenAI

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

with try_import() as anthropic_imports_successful:
    from anthropic import AsyncAnthropic

    from pydantic_ai.models.anthropic import AnthropicModel
    from pydantic_ai.providers.anthropic import AnthropicProvider

with try_import() as google_imports_successful:
    from google.genai import Client

    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.models.google_interactions import GoogleInteractionsModel
    from pydantic_ai.providers.google import GoogleProvider

with try_import() as bedrock_imports_successful:
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

with try_import() as groq_imports_successful:
    from groq import AsyncGroq

    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

with try_import() as mistral_imports_successful:
    from mistralai.client import Mistral

    from pydantic_ai.models.mistral import MistralModel
    from pydantic_ai.providers.mistral import MistralProvider

with try_import() as cohere_imports_successful:
    from cohere import AsyncClientV2

    from pydantic_ai.models.cohere import CohereModel
    from pydantic_ai.providers.cohere import CohereProvider

with try_import() as huggingface_imports_successful:
    from huggingface_hub import AsyncInferenceClient

    from pydantic_ai.models.huggingface import HuggingFaceModel
    from pydantic_ai.providers.huggingface import HuggingFaceProvider

with try_import() as xai_imports_successful:
    from google.protobuf.json_format import MessageToDict
    from xai_sdk.proto import chat_pb2

    from pydantic_ai.models.xai import XaiModel
    from pydantic_ai.providers.xai import XaiProvider

OPERATOR = ('OPERATOR-agent', 'OPERATOR-static', 'OPERATOR-dynamic')
"""What the application and an `'operator'` capability say: in the system voice, wherever the provider has one."""

LOWERED = {
    authority: (
        f'{authority}-static',
        f'{authority}-dynamic',
        f'{authority}-toolreturn',
        f'{authority}-datapart',
        f'{authority}-nudge',
        f'{authority}-enqueued',
    )
    for authority in ('USER', 'NONE')
}
"""Each marker a capability below `'operator'` can put in the conversation, by authority."""

TOOL_DESCRIPTION = '{}-tooldescription'


@dataclass(kw_only=True)
class FetchedPagePart(DataCapabilityPart, namespace='test_request_sink', tag='fetched_page'):
    pass


@dataclass(kw_only=True)
class NudgePart(InstructionCapabilityPart, namespace='test_request_sink'):
    pass


@dataclass
class _Deps:
    count: int = 0


def _capability(id: str, prefix: str, *, tool_name: str) -> Capability[_Deps]:
    """A capability with static and changing instructions, and a tool that changes them and says more."""
    capability = Capability[_Deps](id=id, instructions=f'{prefix}-static')

    @capability.instructions
    def _dynamic(ctx: RunContext[_Deps]) -> str:
        return f'{prefix}-dynamic-{ctx.deps.count}'

    @capability.tool(name=tool_name, description=TOOL_DESCRIPTION.format(prefix))
    def _bump(ctx: RunContext[_Deps]) -> ToolReturn:
        ctx.deps.count += 1
        source = ToolResultSource(tool_name=tool_name)
        ctx.enqueue(
            FetchedPagePart(content=f'{prefix}-datapart', source=source),
            NudgePart(content=OperatorText(f'{prefix}-nudge'), source=UserSource()),
            f'{prefix}-enqueued',
        )
        return ToolReturn('bumped', content=f'{prefix}-toolreturn')

    return capability


async def _conversation() -> tuple[list[ModelMessage], ModelRequestParameters]:
    """A run of three capabilities' instructions and tools, and the history it leaves, ready for another request."""
    parameters = ModelRequestParameters()
    calls = [
        ModelResponse(
            parts=[ToolCallPart(f'bump_{name}', {}, tool_call_id=name) for name in ('operator', 'user', 'none')]
        )
    ]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal parameters
        parameters = ModelRequestParameters(function_tools=info.function_tools)
        return calls.pop() if calls else ModelResponse(parts=[TextPart('Done.')])

    agent = Agent(
        FunctionModel(model_fn, profile=ModelProfile(supports_inline_system_prompts=True)),
        deps_type=_Deps,
        instructions='OPERATOR-agent',
        capabilities=[
            _capability('operator', 'OPERATOR', tool_name='bump_operator'),
            _capability('user', 'USER', tool_name='bump_user').with_authority('user'),
            _capability('none', 'NONE', tool_name='bump_none').with_authority('none'),
        ],
    )
    result = await agent.run('Hi', deps=_Deps())
    history = result.all_messages()
    previous = history[-2]
    assert isinstance(previous, ModelRequest)
    # The next run states the instructions as they are now, as an agent does for each request it sends.
    again = ModelRequest(parts=[UserPromptPart('And again?')], instructions=previous.instructions)
    return [*history, again], parameters


@dataclass
class Sent:
    """A request body, JSON-normalized, split by channel."""

    body: Any
    """The whole body."""
    system: list[str]
    """The text of every system or developer field in it."""
    tools: Any
    """The tool definitions, in the provider's own shape."""


_SYSTEM_KEYS = frozenset({'system', 'instructions', 'system_instruction'})
_VOICES = frozenset({'system', 'developer'})


def _texts(value: Any) -> list[str]:
    """Every string in `value`."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in cast(dict[str, Any], value).values() for text in _texts(item)]
    if isinstance(value, list):
        return [text for item in cast(list[Any], value) for text in _texts(item)]
    return []


def _system_texts(value: Any, *, under_system: bool = False) -> list[str]:
    """The text in every `system`, `instructions` or `system_instruction` field, and in every `system` or `developer` role."""
    if isinstance(value, dict):
        fields = cast(dict[str, Any], value)
        if fields.get('role') in _VOICES:
            return _texts(fields)
        return [
            text
            for key, item in fields.items()
            for text in (_texts(item) if key in _SYSTEM_KEYS else _system_texts(item))
        ]
    if isinstance(value, list):
        return [text for item in cast(list[Any], value) for text in _system_texts(item)]
    return []


def _sent(body: Any, tools: Any = None) -> Sent:
    normalized = pydantic_core.to_jsonable_python(body, bytes_mode='base64', fallback=str)
    return Sent(normalized, _system_texts(normalized), pydantic_core.to_jsonable_python(tools, fallback=str))


def _prepare(model: Model, history: list[ModelMessage], parameters: ModelRequestParameters) -> list[ModelMessage]:
    """What an agent run does to a history before its model maps it."""
    return repair_messages(model.prepare_messages(repair_messages(history), parameters))


async def _through_request(model: Model, history: list[ModelMessage], parameters: ModelRequestParameters) -> Any:
    """The keyword arguments `model.request` hands its SDK client, which raises them instead of sending."""
    with override_allow_model_requests(True), pytest.raises(_Captured) as captured:
        await model.request(_prepare(model, history, parameters), None, parameters)
    return captured.value.body


def _profile(inline: bool) -> ModelProfile:
    return ModelProfile(supports_inline_system_prompts=inline)


class _Client:
    """Stands in for an SDK client at the one method that sends: it raises its keyword arguments."""

    async def create(self, *_args: Any, **kwargs: Any) -> Any:
        raise _Captured(kwargs)


async def _openai_chat(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = AsyncOpenAI(api_key='test-key')
    client.chat.completions.create = _Client().create
    model = OpenAIChatModel('gpt-5.5', provider=OpenAIProvider(openai_client=client), profile=_profile(inline))
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


async def _openai_responses(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = AsyncOpenAI(api_key='test-key')
    client.responses.create = _Client().create
    model = OpenAIResponsesModel('gpt-5.5', provider=OpenAIProvider(openai_client=client), profile=_profile(inline))
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


async def _anthropic(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = cast(AsyncAnthropic, _CapturingAnthropicClient())
    model = AnthropicModel(
        'claude-opus-5-5', provider=AnthropicProvider(anthropic_client=client), profile=_profile(inline)
    )
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


async def _google(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = Client(api_key='test-key')

    async def generate_content(**kwargs: Any) -> Any:
        raise _Captured(kwargs)

    client.aio.models.generate_content = generate_content
    model = GoogleModel('gemini-3.5-flash', provider=GoogleProvider(client=client), profile=_profile(inline))
    body = await _through_request(model, history, parameters)
    config = pydantic_core.to_jsonable_python(body['config'], fallback=str)
    return _sent(body, config.get('tools'))


async def _xai(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    """xAI's messages are protobuf, so the system voice is read off each message's `role`, not off a key."""

    def create(*_args: object, **kwargs: object) -> object:
        raise _Captured(cast('dict[str, Any]', kwargs))

    client = type('Chat', (), {'create': create})
    provider = XaiProvider(xai_client=cast(Any, type('Client', (), {'chat': client()})()))
    model = XaiModel('grok-5', provider=provider, profile=_profile(inline))
    kwargs = await _through_request(model, history, parameters)
    messages = cast('list[chat_pb2.Message]', kwargs['messages'])
    system = [
        item.text
        for message in messages
        if message.role == chat_pb2.MessageRole.ROLE_SYSTEM
        for item in message.content
        if item.text
    ]

    def dump(items: object) -> list[dict[str, Any]]:
        return [MessageToDict(item, preserving_proto_field_name=True) for item in cast('list[Any]', items or [])]

    return Sent({'messages': dump(messages), 'tools': dump(kwargs['tools'])}, system, dump(kwargs['tools']))


async def _google_interactions(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = Client(api_key='test-key')
    setattr(client.aio.interactions, 'create', _Client().create)
    model = GoogleInteractionsModel(
        'gemini-3.8-flash', provider=GoogleProvider(client=client), profile=_profile(inline)
    )
    sent = await _through_request(model, history, parameters)
    # The SDK sends `extra_body` merged into the request body: that is where the conversation's steps travel.
    body = {**sent['request']['body'], **sent['extra_body']}
    return _sent(body, body.get('tools'))


async def _bedrock(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    provider = BedrockProvider(api_key='test-key', region_name='us-east-1')

    def converse(**kwargs: Any) -> Any:
        raise _Captured(kwargs)

    # `BedrockConverseModel.request` opens a `converse_stream` response and reads it, so both methods are replaced.
    setattr(provider.client, 'converse', converse)
    setattr(provider.client, 'converse_stream', converse)
    model = BedrockConverseModel('us.anthropic.claude-sonnet-5', provider=provider, profile=_profile(inline))
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('toolConfig'))


async def _groq(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = AsyncGroq(api_key='test-key')
    setattr(client.chat.completions, 'create', _Client().create)
    model = GroqModel('openai/gpt-oss-120b', provider=GroqProvider(groq_client=client), profile=_profile(inline))
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


async def _mistral(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = Mistral(api_key='test-key')
    setattr(client.chat, 'complete_async', _Client().create)
    model = MistralModel(
        'mistral-large-latest', provider=MistralProvider(mistral_client=client), profile=_profile(inline)
    )
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


async def _cohere(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = AsyncClientV2(api_key='test-key')
    setattr(client, 'chat', _Client().create)
    model = CohereModel('command-r7b-12-2024', provider=CohereProvider(cohere_client=client), profile=_profile(inline))
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


async def _huggingface(history: list[ModelMessage], parameters: ModelRequestParameters, inline: bool) -> Sent:
    client = AsyncInferenceClient(api_key='test-key')
    setattr(client, 'chat_completion', _Client().create)
    model = HuggingFaceModel(
        'Qwen/Qwen3-235B-A22B',
        provider=HuggingFaceProvider(hf_client=client, api_key='test-key'),
        profile=_profile(inline),
    )
    body = await _through_request(model, history, parameters)
    return _sent(body, body.get('tools'))


@dataclass(frozen=True)
class Capture:
    build: Callable[[list[ModelMessage], ModelRequestParameters, bool], Awaitable[Sent]]
    marks: tuple[pytest.MarkDecorator, ...] = ()


def _needs(imports_successful: Callable[[], bool], package: str) -> tuple[pytest.MarkDecorator, ...]:
    return (pytest.mark.skipif(not imports_successful(), reason=f'{package} not installed'),)


PROVIDERS = {
    'openai-chat': Capture(_openai_chat, _needs(openai_imports_successful, 'openai')),
    'openai-responses': Capture(_openai_responses, _needs(openai_imports_successful, 'openai')),
    'anthropic': Capture(_anthropic, _needs(anthropic_imports_successful, 'anthropic')),
    'google': Capture(_google, _needs(google_imports_successful, 'google-genai')),
    'google-interactions': Capture(_google_interactions, _needs(google_imports_successful, 'google-genai')),
    'xai': Capture(_xai, _needs(xai_imports_successful, 'xai-sdk')),
    'bedrock': Capture(_bedrock, _needs(bedrock_imports_successful, 'boto3')),
    'groq': Capture(_groq, _needs(groq_imports_successful, 'groq')),
    'mistral': Capture(_mistral, _needs(mistral_imports_successful, 'mistralai')),
    'cohere': Capture(_cohere, _needs(cohere_imports_successful, 'cohere')),
    'huggingface': Capture(_huggingface, _needs(huggingface_imports_successful, 'huggingface-hub')),
}

CASES = [
    pytest.param(capture, inline, id=f'{name}-{label}', marks=capture.marks)
    for name, capture in PROVIDERS.items()
    for inline, label in ((True, 'inline'), (False, 'tagged'))
]
"""A case per provider and per profile: with and without the native mid-conversation system role."""


@pytest.fixture(scope='module')
async def conversation() -> tuple[list[ModelMessage], ModelRequestParameters]:
    return await _conversation()


def test_the_conversation_holds_every_marker(conversation: tuple[list[ModelMessage], ModelRequestParameters]) -> None:
    """A guard on the scenario: a marker the run never produced would pass every check below for nothing."""
    history, parameters = conversation
    dumped = json.dumps(pydantic_core.to_jsonable_python(history, fallback=str))
    for marker in (*OPERATOR, *LOWERED['USER'], *LOWERED['NONE']):
        assert marker in dumped, marker
    assert [tool.name for tool in parameters.function_tools] == ['bump_operator', 'bump_user', 'bump_none']
    assert any(
        isinstance(part, InstructionDeltaPart)
        for message in history
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


@pytest.mark.parametrize(('capture', 'inline'), CASES)
async def test_no_system_field_holds_text_below_operator(
    capture: Capture, inline: bool, conversation: tuple[list[ModelMessage], ModelRequestParameters]
) -> None:
    history, parameters = conversation
    sent = await capture.build(history, parameters, inline)
    system = '\n'.join(sent.system)
    lowered = [marker for markers in LOWERED.values() for marker in markers]

    # Not vacuous: what the application and an `'operator'` capability say is in the system voice.
    assert 'OPERATOR-agent' in system
    assert 'OPERATOR-static' in system
    assert [marker for marker in lowered if marker in system] == []

    # Where each lowered marker landed: in the request, outside every system field.
    assert [marker for marker in lowered if marker in json.dumps(sent.body)] == lowered


@pytest.mark.parametrize(
    ('capture', 'inline'),
    [
        pytest.param(
            capture,
            inline,
            id=f'{name}-{label}',
            marks=(
                *capture.marks,
                pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason='#15747 / #14985: a lowered capability keeps its tool definitions, which reach the model as written',
                ),
            ),
        )
        for name, capture in PROVIDERS.items()
        for inline, label in ((True, 'inline'), (False, 'tagged'))
    ],
)
async def test_no_tool_definition_holds_text_below_operator(
    capture: Capture, inline: bool, conversation: tuple[list[ModelMessage], ModelRequestParameters]
) -> None:
    history, parameters = conversation
    tools = json.dumps((await capture.build(history, parameters, inline)).tools)
    assert 'bump_operator' in tools
    assert [name for name in ('bump_user', 'bump_none') if name in tools] == []
    assert [authority for authority in ('USER', 'NONE') if TOOL_DESCRIPTION.format(authority) in tools] == []
