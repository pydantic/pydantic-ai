from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Generic, Literal, TypeVar

import pytest
from opentelemetry.trace import NoOpTracerProvider
from pydantic_core import ErrorDetails, to_json

from pydantic_ai import (
    Agent,
    AudioUrl,
    BinaryContent,
    CachePoint,
    DocumentUrl,
    FilePart,
    FinalResultEvent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    ModelRetry,
    ModelSource,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    RetryFeedbackPart,
    RetryInfo,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    VideoUrl,
    _otel_messages,
)
from pydantic_ai._instrumentation import MessageJsonCache, has_stale_message_json
from pydantic_ai._run_context import RunContext
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import (
    CapabilityInstructionSource,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CapabilitySource,
    CompactionPart,
    DataCapabilityPart,
    ImportedSource,
    InstructionBaselinePart,
    InstructionCapabilityPart,
    InstructionDeltaPart,
    InstructionId,
    InstructionPart,
    LoadCapabilityCallPart,
    LoadCapabilityReturnPart,
    ModelRequestPart,
    ModelResponsePart,
    ModelSettingsDeltaPart,
    NativeToolSearchCallPart,
    NativeToolSearchReturnPart,
    OperatorSource,
    OperatorText,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]  # TODO(v3): remove RetryPromptPart
    SpeechPart,
    StatePart,
    ToolAvailabilityDeltaPart,
    ToolResultSource,
    ToolSearchCallPart,
    ToolSearchReturnPart,
    WorkspaceSource,
)
from pydantic_ai.models import Model, ModelProfile, ModelRequestContext, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings, InstrumentedModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RequestUsage
from pydantic_ai.workspaces import AuthorityWorkspace, LocalWorkspaceBackend, Workspace
from tests.function_model_prefix import REQUEST_SCOPED_PROMPT_DROPPED

from .._inline_snapshot import snapshot, warns
from ..conftest import IsDatetime, IsFloat, IsInt, IsStr, legacy_retry_prompt_part, try_import
from ..manifests import assert_classified, union_members

with try_import() as imports_successful:
    from logfire.testing import CaptureLogfire

pytestmark = [
    pytest.mark.skipif(not imports_successful(), reason='logfire not installed'),
]


def deprecated_instrumentation_settings(
    version: Literal[2, 3, 4], *, include_binary_content: bool = True, include_content: bool = True
) -> InstrumentationSettings:
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'Instrumentation format versions 2, 3, and 4 are deprecated',
    ):
        return InstrumentationSettings(
            version=version, include_binary_content=include_binary_content, include_content=include_content
        )


class MyModel(Model):
    # Use a system and model name that have a known price
    @property
    def system(self) -> str:
        return 'openai'

    @property
    def model_name(self) -> str:
        return 'gpt-4o'

    @property
    def base_url(self) -> str:
        return 'https://example.com:8000/foo'

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        return ModelResponse(
            parts=[
                TextPart('text1'),
                ToolCallPart('tool1', 'args1', 'tool_call_1'),
                ToolCallPart('tool2', {'args2': 3}, 'tool_call_2'),
                TextPart('text2'),
                {},  # test unexpected parts  # pyright: ignore[reportArgumentType]
            ],
            usage=RequestUsage(
                input_tokens=100,
                output_tokens=200,
                cache_write_tokens=10,
                cache_read_tokens=20,
                input_audio_tokens=10,
                cache_audio_read_tokens=5,
                output_audio_tokens=30,
                output_reasoning_tokens=30,
                details={'reasoning_tokens': 30},
            ),
            model_name='gpt-4o-2024-11-20',
            provider_details=dict(finish_reason='stop', foo='bar'),
            provider_response_id='response_id',
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        yield MyResponseStream(model_request_parameters=model_request_parameters)

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        return RequestUsage(input_tokens=10)


class MyResponseStream(StreamedResponse):
    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        self._usage = RequestUsage(input_tokens=300, output_tokens=400)
        for event in self._parts_manager.handle_text_delta(vendor_part_id=0, content='text1'):
            yield event
        for event in self._parts_manager.handle_text_delta(vendor_part_id=0, content='text2'):
            yield event

    @property
    def model_name(self) -> str:
        return 'gpt-4o-2024-11-20'

    @property
    def provider_name(self) -> str:
        return 'openai'

    @property
    def provider_url(self) -> str:
        return 'https://api.openai.com'

    @property
    def timestamp(self) -> datetime:
        return datetime(2022, 1, 1)


async def test_instrumented_model(capfire: CaptureLogfire):
    model = InstrumentedModel(MyModel(), InstrumentationSettings())
    assert model.system == 'openai'
    assert model.model_name == 'gpt-4o'
    assert model.model_id == 'openai:gpt-4o'

    messages = [
        ModelRequest(
            instructions='instructions',
            parts=[
                SystemPromptPart('system_prompt'),
                UserPromptPart('user_prompt'),
                ToolReturnPart('tool3', 'tool_return_content', 'tool_call_3'),
                legacy_retry_prompt_part('retry_prompt1', tool_name='tool4', tool_call_id='tool_call_4'),
                legacy_retry_prompt_part('retry_prompt2'),
                {},  # test unexpected parts  # pyright: ignore[reportArgumentType]
            ],
            timestamp=IsDatetime(),
        ),
        ModelResponse(parts=[TextPart('text3')]),
    ]
    await model.request(
        messages,
        model_settings=ModelSettings(temperature=1),
        model_request_parameters=ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
            output_tools=[],
            output_mode='text',
            output_object=None,
        ),
    )

    assert capfire.exporter.exported_spans_as_dict(parse_json_attributes=True) == snapshot(
        [
            {
                'name': 'chat gpt-4o',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 2000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'openai',
                    'gen_ai.system': 'openai',
                    'gen_ai.request.model': 'gpt-4o',
                    'server.address': 'example.com',
                    'server.port': 8000,
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                    'gen_ai.request.temperature': 1,
                    'logfire.msg': 'chat gpt-4o',
                    'gen_ai.input.messages': [
                        {'role': 'system', 'parts': [{'type': 'text', 'content': 'system_prompt'}]},
                        {
                            'role': 'user',
                            'parts': [
                                {'type': 'text', 'content': 'user_prompt'},
                                {
                                    'type': 'tool_call_response',
                                    'id': 'tool_call_3',
                                    'name': 'tool3',
                                    'result': 'tool_return_content',
                                },
                                {
                                    'type': 'tool_call_response',
                                    'id': 'tool_call_4',
                                    'name': 'tool4',
                                    'result': """\
retry_prompt1

Fix the errors and try again.\
""",
                                },
                                {
                                    'type': 'text',
                                    'content': """\
Validation feedback:
retry_prompt2

Fix the errors and try again.\
""",
                                },
                            ],
                        },
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'text3'}]},
                    ],
                    'gen_ai.output.messages': [
                        {
                            'role': 'assistant',
                            'parts': [
                                {'type': 'text', 'content': 'text1'},
                                {'type': 'tool_call', 'id': 'tool_call_1', 'name': 'tool1', 'arguments': 'args1'},
                                {'type': 'tool_call', 'id': 'tool_call_2', 'name': 'tool2', 'arguments': {'args2': 3}},
                                {'type': 'text', 'content': 'text2'},
                            ],
                        }
                    ],
                    'pydantic_ai.instructions': [{'source': None, 'name': None, 'dynamic': False}],
                    'logfire.span_type': 'span',
                    'gen_ai.response.model': 'gpt-4o-2024-11-20',
                    'gen_ai.response.id': 'response_id',
                    'gen_ai.system_instructions': [{'type': 'text', 'content': 'instructions'}],
                    'gen_ai.usage.cache_creation.input_tokens': 10,
                    'gen_ai.usage.cache_read.input_tokens': 20,
                    'gen_ai.usage.details.reasoning_tokens': 30,
                    'gen_ai.usage.details.cache_write_tokens': 10,
                    'gen_ai.usage.details.cache_read_tokens': 20,
                    'gen_ai.usage.details.input_audio_tokens': 10,
                    'gen_ai.usage.details.cache_audio_read_tokens': 5,
                    'gen_ai.usage.details.output_audio_tokens': 30,
                    'gen_ai.usage.input_tokens': 100,
                    'gen_ai.usage.output_tokens': 200,
                    'gen_ai.usage.reasoning.output_tokens': 30,
                    'operation.cost': 0.002225,
                },
            },
        ]
    )

    assert capfire.log_exporter.exported_logs_as_dicts() == snapshot([])


@pytest.mark.parametrize('include_content', [True, False])
async def test_system_instructions_one_part_per_source(capfire: CaptureLogfire, include_content: bool):
    agent = Agent(
        TestModel(),
        instructions='Be brief.',
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(include_content=include_content)),
            Capability(id='planning', instructions='Plan first.'),
        ],
    )
    await agent.run('hi')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    [chat] = [span for span in spans if span['name'].startswith('chat ')]
    [run] = [span for span in spans if 'pydantic_ai.all_messages' in span['attributes']]
    identities = [
        {'source': {'kind': 'agent'}, 'name': None, 'dynamic': False},
        {'source': {'kind': 'capability', 'id': 'planning'}, 'name': None, 'dynamic': False},
    ]
    for span in (chat, run):
        attributes = span['attributes']
        assert attributes['pydantic_ai.instructions'] == identities
        if include_content:
            assert attributes['gen_ai.system_instructions'] == [
                {'type': 'text', 'content': 'Be brief.'},
                {'type': 'text', 'content': 'Plan first.'},
            ]
        else:
            assert 'gen_ai.system_instructions' not in attributes
    assert chat['attributes']['logfire.json_schema']['properties']['pydantic_ai.instructions'] == {'type': 'array'}


async def test_system_instructions_skip_blank_parts(capfire: CaptureLogfire):
    agent = Agent(TestModel(), instructions='Be brief.', capabilities=[Instrumentation()])

    @agent.instructions
    def nothing_to_add() -> str:
        return '  \n'

    @agent.instructions(name='plan')
    def plan() -> str:
        return 'Plan first.'

    await agent.run('hi')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    [chat] = [span for span in spans if span['name'].startswith('chat ')]
    [run] = [span for span in spans if 'pydantic_ai.all_messages' in span['attributes']]
    for span in (chat, run):
        attributes = span['attributes']
        # The blank part is left out of both attributes, so their indexes stay aligned.
        assert attributes['gen_ai.system_instructions'] == [
            {'type': 'text', 'content': 'Be brief.'},
            {'type': 'text', 'content': 'Plan first.'},
        ]
        assert attributes['pydantic_ai.instructions'] == [
            {'source': {'kind': 'agent'}, 'name': None, 'dynamic': False},
            {'source': {'kind': 'agent'}, 'name': 'plan', 'dynamic': True},
        ]


async def test_instrumented_model_not_recording():
    model = InstrumentedModel(
        MyModel(),
        InstrumentationSettings(tracer_provider=NoOpTracerProvider()),
    )

    messages: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart('system_prompt')], timestamp=IsDatetime())]
    await model.request(
        messages,
        model_settings=ModelSettings(temperature=1),
        model_request_parameters=ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
            output_tools=[],
            output_mode='text',
            output_object=None,
        ),
    )


class MalformedPortModel(MyModel):
    @property
    def base_url(self) -> str:
        return 'https://example.com:notaport/foo'


async def test_instrumented_model_malformed_base_url_port(capfire: CaptureLogfire):
    """A `base_url` whose port isn't an integer omits the server attributes instead of failing the request.

    `urlparse` accepts the URL and only raises when `hostname`/`port` are read, so this is a unit test:
    no real provider produces a `base_url` that survives client construction and fails at attribute-building.
    """
    model = InstrumentedModel(MalformedPortModel(), InstrumentationSettings())

    await model.request(
        [ModelRequest(parts=[UserPromptPart('user_prompt')])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )

    [span] = capfire.exporter.exported_spans_as_dict()
    assert {k: v for k, v in span['attributes'].items() if k.startswith('server.')} == snapshot({})


def test_agent_run_span_aggregates_reasoning_output_tokens(capfire: CaptureLogfire):
    """The run span sums `gen_ai.usage.reasoning.output_tokens` under the aggregated namespace, like the other counts."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('done')],
            usage=RequestUsage(input_tokens=10, output_tokens=200, output_reasoning_tokens=30),
        )

    agent = Agent(FunctionModel(respond), capabilities=[Instrumentation()])
    agent.run_sync('Hello')

    spans = capfire.exporter.exported_spans_as_dict()
    [run_span] = [span for span in spans if 'gen_ai.aggregated_usage.output_tokens' in span['attributes']]
    assert {k: v for k, v in run_span['attributes'].items() if k.startswith('gen_ai.aggregated_usage.')} == snapshot(
        {
            'gen_ai.aggregated_usage.input_tokens': 10,
            'gen_ai.aggregated_usage.output_tokens': 200,
            'gen_ai.aggregated_usage.reasoning.output_tokens': 30,
        }
    )
    [chat_span] = [span for span in spans if 'gen_ai.usage.output_tokens' in span['attributes']]
    assert chat_span['attributes']['gen_ai.usage.reasoning.output_tokens'] == 30


async def test_instrumented_model_wrapped_model_server_attributes(capfire: CaptureLogfire):
    """A wrapper between the instrumentation and the concrete model still reports the server attributes.

    Every durability engine and `ConcurrencyLimitedModel` interpose a `WrapperModel` here, so a wrapper
    that didn't forward `base_url` would silently drop `server.*` from all of their spans.
    """
    model = InstrumentedModel(WrapperModel(MyModel()), InstrumentationSettings())

    await model.request(
        [ModelRequest(parts=[UserPromptPart('user_prompt')])],
        model_settings=None,
        model_request_parameters=ModelRequestParameters(),
    )

    [span] = capfire.exporter.exported_spans_as_dict()
    assert {k: v for k, v in span['attributes'].items() if k.startswith('server.')} == snapshot(
        {'server.address': 'example.com', 'server.port': 8000}
    )


def test_input_messages_json_matches_whole_history_with_and_without_cache():
    """A per-run cache produces output byte-identical to serializing the whole history at once.

    Walks growing prefixes through one shared cache (as an agent run does) and compares each result
    to both the uncached path and a fresh whole-history `to_json`. The empty `ModelRequest` maps to
    no OTel message and must be dropped from the array, not emitted as an empty fragment. Unit test:
    byte-identity between the cached and uncached serialization paths isn't observable through the
    public API (both produce the same span attribute).
    """
    settings = InstrumentationSettings()
    cache: MessageJsonCache = {}
    history: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('sys'), UserPromptPart('hello')]),
        ModelRequest(parts=[]),
        ModelResponse(parts=[ToolCallPart('tool', {'a': 1}, 'call_1')]),
        ModelRequest(parts=[ToolReturnPart('tool', 'result', 'call_1')]),
        ModelResponse(parts=[TextPart('done')]),
    ]
    for length in range(len(history) + 1):
        prefix = history[:length]
        whole = to_json(settings.messages_to_otel_messages(prefix))
        assert settings._input_messages_json(prefix, cache) == whole  # pyright: ignore[reportPrivateUsage]
        assert settings._input_messages_json(prefix, None) == whole  # pyright: ignore[reportPrivateUsage]


def test_input_messages_json_refreshes_when_message_parts_are_replaced():
    """A cached message whose `parts` list is reassigned (e.g. dynamic system prompt re-evaluation)
    is re-serialized rather than served stale, keeping a single entry per message. Unit test: the
    refresh isn't observable through the public API — cached and refreshed paths emit the same span
    attribute."""
    settings = InstrumentationSettings()
    cache: MessageJsonCache = {}
    message = ModelRequest(parts=[SystemPromptPart('old', dynamic_ref='ref')])

    before = settings._input_messages_json([message], cache)  # pyright: ignore[reportPrivateUsage]
    assert b'old' in before

    message.parts = [SystemPromptPart('new', dynamic_ref='ref')]
    after = settings._input_messages_json([message], cache)  # pyright: ignore[reportPrivateUsage]
    assert b'new' in after and b'old' not in after
    assert len(cache) == 1


def test_input_messages_json_withholds_ids_with_and_without_cache():
    """`withheld_ids` mask a state statement's `capability_id`, including in a fragment cached before they were given.

    Unit test: the agent run that passes a cache never withholds state ids, as the messages it records have the
    statements rendered as text, so a cached fragment the ids reach later isn't observable through the public API.
    """
    settings = InstrumentationSettings()
    cache: MessageJsonCache = {}
    message = ModelRequest(
        parts=[StatePart(key='status', content='ok', source=OperatorSource(), capability_id='tenant.example')]
    )

    assert b'tenant.example' in settings._input_messages_json([message], cache)  # pyright: ignore[reportPrivateUsage]
    withheld = frozenset({'tenant.example'})
    for json_cache in (cache, None):
        serialized = settings._input_messages_json([message], json_cache, withheld)  # pyright: ignore[reportPrivateUsage]
        assert b'tenant.example' not in serialized and b'[REDACTED]' in serialized


def test_input_messages_json_evicts_entries_for_dropped_messages():
    """Entries for messages no longer in the input history are evicted, so a pruning or rebuilding
    history processor keeps the cache (and the messages it holds alive) bounded by the current
    history instead of accumulating every message ever serialized until run end. Unit test: cache
    contents and entry identity aren't observable through the public API or recorded HTTP traffic —
    the memory bound is invisible in span output."""
    settings = InstrumentationSettings()
    cache: MessageJsonCache = {}
    first = ModelRequest(parts=[UserPromptPart('first')])
    second = ModelResponse(parts=[TextPart('second')])
    third = ModelRequest(parts=[UserPromptPart('third')])

    settings._input_messages_json([first, second], cache)  # pyright: ignore[reportPrivateUsage]
    assert set(cache) == {id(first), id(second)}
    second_entry = cache[id(second)]

    settings._input_messages_json([second, third], cache)  # pyright: ignore[reportPrivateUsage]
    assert set(cache) == {id(second), id(third)}
    assert cache[id(second)] is second_entry


def test_has_stale_message_json_detection_boundaries():
    """`has_stale_message_json` flags only entries that are still valid (same `parts` list) yet
    byte-stale, i.e. a message mutated in place below its `parts` list. Uncached messages are
    skipped, and so are entries whose `parts` list was reassigned — the next request's
    serialization would have refreshed those, so they can't have produced a stale span. Unit test:
    the individual entry states can't be isolated through the public API.
    """
    settings = InstrumentationSettings()
    cache: MessageJsonCache = {}
    prompt = UserPromptPart('original')
    request = ModelRequest(parts=[prompt])
    response = ModelResponse(parts=[TextPart('reply')])
    settings._input_messages_json([request, response], cache)  # pyright: ignore[reportPrivateUsage]

    assert not has_stale_message_json(settings, [request, response], cache)
    assert not has_stale_message_json(settings, [ModelRequest(parts=[UserPromptPart('uncached')])], cache)

    prompt.content = 'mutated'
    assert has_stale_message_json(settings, [request, response], cache)

    request.parts = [UserPromptPart('rebuilt')]
    assert not has_stale_message_json(settings, [request, response], cache)


async def test_instrumented_model_serializes_lone_surrogates_without_crashing(capfire: CaptureLogfire):
    """Lone surrogates in message content make `to_json` raise; instrumentation must not crash the run.

    Text decoded with `errors='surrogateescape'` can carry unpaired surrogates. `to_json` rejects
    them, so `handle_messages` falls back to a serializer that escapes them instead of propagating.
    """
    model = InstrumentedModel(MyModel(), InstrumentationSettings())

    surrogate = 'before\udce4after'
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(surrogate)], timestamp=IsDatetime())]
    await model.request(messages, model_settings=None, model_request_parameters=ModelRequestParameters())

    attributes = capfire.exporter.exported_spans_as_dict()[0]['attributes']
    assert attributes['gen_ai.input.messages'] == snapshot(
        '[{"role":"user","parts":[{"type":"text","content":"before\\udce4after"}]}]'
    )


def test_safe_to_json_falls_back_on_lone_surrogates():
    """`safe_to_json` returns `to_json` output normally and escapes lone surrogates on the fallback."""
    from pydantic_ai._instrumentation import safe_to_json

    assert safe_to_json({'a': [1, 'b']}) == snapshot(b'{"a":[1,"b"]}')
    assert safe_to_json('x\udce4y') == snapshot(b'"x\\udce4y"')


def test_instrumentation_settings_rejects_removed_version():
    with pytest.raises(ValueError, match='Instrumentation version must be one of 2, 3, 4, 5, or 6'):
        InstrumentationSettings(version=1)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize('version', [2, 3, 4])
def test_instrumentation_settings_warns_for_deprecated_versions(version: Literal[2, 3, 4]):
    settings = deprecated_instrumentation_settings(version=version)
    assert settings.version == version


def test_instrumentation_settings_current_version_does_not_warn(recwarn: pytest.WarningsRecorder):
    InstrumentationSettings()
    InstrumentationSettings(version=5)
    deprecation_warnings = [w for w in recwarn if issubclass(w.category, PydanticAIDeprecationWarning)]
    assert deprecation_warnings == []


async def test_instrumented_model_stream(capfire: CaptureLogfire):
    model = InstrumentedModel(MyModel(), InstrumentationSettings())

    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart('user_prompt'),
            ],
            timestamp=IsDatetime(),
        ),
    ]
    async with model.request_stream(
        messages,
        model_settings=ModelSettings(temperature=1),
        model_request_parameters=ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
            output_tools=[],
            output_mode='text',
            output_object=None,
        ),
    ) as response_stream:
        assert [event async for event in response_stream] == snapshot(
            [
                PartStartEvent(index=0, part=TextPart(content='text1')),
                FinalResultEvent(tool_name=None, tool_call_id=None),
                PartDeltaEvent(index=0, delta=TextPartDelta(content_delta='text2')),
                PartEndEvent(index=0, part=TextPart(content='text1text2')),
            ]
        )

    assert capfire.exporter.exported_spans_as_dict(parse_json_attributes=True) == snapshot(
        [
            {
                'name': 'chat gpt-4o',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 2000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'openai',
                    'gen_ai.system': 'openai',
                    'gen_ai.request.model': 'gpt-4o',
                    'server.address': 'example.com',
                    'server.port': 8000,
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                    'gen_ai.request.temperature': 1,
                    'logfire.msg': 'chat gpt-4o',
                    'gen_ai.input.messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'user_prompt'}]}],
                    'gen_ai.output.messages': [
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'text1text2'}]}
                    ],
                    'logfire.span_type': 'span',
                    'gen_ai.response.model': 'gpt-4o-2024-11-20',
                    'gen_ai.usage.input_tokens': 300,
                    'gen_ai.usage.output_tokens': 400,
                    'operation.cost': 0.00475,
                    'gen_ai.client.operation.time_to_first_chunk': IsFloat(),
                    'gen_ai.response.time_to_first_chunk': IsFloat(),
                },
            },
        ]
    )

    assert capfire.log_exporter.exported_logs_as_dicts() == snapshot([])

    # Streaming records the time-to-first-chunk histogram (value is non-deterministic, so
    # assert shape rather than snapshot the float).
    ttft_metrics = [
        m for m in capfire.get_collected_metrics() if m['name'] == 'gen_ai.client.operation.time_to_first_chunk'
    ]
    assert len(ttft_metrics) == 1
    assert ttft_metrics[0]['unit'] == 's'
    assert len(ttft_metrics[0]['data']['data_points']) == 1


async def test_instrumented_model_stream_break(capfire: CaptureLogfire):
    model = InstrumentedModel(MyModel(), InstrumentationSettings())

    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart('user_prompt'),
            ],
            timestamp=IsDatetime(),
        ),
    ]

    with pytest.raises(RuntimeError):
        async with model.request_stream(
            messages,
            model_settings=ModelSettings(temperature=1),
            model_request_parameters=ModelRequestParameters(
                function_tools=[],
                allow_text_output=True,
                output_tools=[],
                output_mode='text',
                output_object=None,
            ),
        ) as response_stream:
            async for event in response_stream:  # pragma: no branch
                assert event == PartStartEvent(index=0, part=TextPart(content='text1'))
                raise RuntimeError

    assert capfire.exporter.exported_spans_as_dict(parse_json_attributes=True) == snapshot(
        [
            {
                'name': 'chat gpt-4o',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 3000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'openai',
                    'gen_ai.system': 'openai',
                    'gen_ai.request.model': 'gpt-4o',
                    'server.address': 'example.com',
                    'server.port': 8000,
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                    'gen_ai.request.temperature': 1,
                    'logfire.msg': 'chat gpt-4o',
                    'gen_ai.input.messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'user_prompt'}]}],
                    'gen_ai.output.messages': [{'role': 'assistant', 'parts': [{'type': 'text', 'content': 'text1'}]}],
                    'logfire.span_type': 'span',
                    'gen_ai.response.model': 'gpt-4o-2024-11-20',
                    'gen_ai.usage.input_tokens': 300,
                    'gen_ai.usage.output_tokens': 400,
                    'operation.cost': 0.00475,
                    'gen_ai.client.operation.time_to_first_chunk': IsFloat(),
                    'gen_ai.response.time_to_first_chunk': IsFloat(),
                    'logfire.exception.fingerprint': '0000000000000000000000000000000000000000000000000000000000000000',
                    'logfire.level_num': 17,
                },
                'events': [
                    {
                        'name': 'exception',
                        'timestamp': 2000000000,
                        'attributes': {
                            'exception.type': 'RuntimeError',
                            'exception.message': '',
                            'exception.stacktrace': 'RuntimeError',
                            'exception.escaped': 'False',
                        },
                    }
                ],
            },
        ]
    )

    assert capfire.log_exporter.exported_logs_as_dicts() == snapshot([])


async def test_instrumented_model_attributes_mode(capfire: CaptureLogfire):
    model = InstrumentedModel(MyModel(), InstrumentationSettings())
    assert model.system == 'openai'
    assert model.model_name == 'gpt-4o'

    messages = [
        ModelRequest(
            instructions='instructions',
            parts=[
                SystemPromptPart('system_prompt'),
                UserPromptPart('user_prompt'),
                ToolReturnPart('tool3', 'tool_return_content', 'tool_call_3'),
                legacy_retry_prompt_part('retry_prompt1', tool_name='tool4', tool_call_id='tool_call_4'),
                legacy_retry_prompt_part('retry_prompt2'),
                {},  # test unexpected parts  # pyright: ignore[reportArgumentType]
            ],
            timestamp=IsDatetime(),
        ),
        ModelResponse(parts=[TextPart('text3')]),
    ]
    await model.request(
        messages,
        model_settings=ModelSettings(temperature=1),
        model_request_parameters=ModelRequestParameters(
            function_tools=[],
            allow_text_output=True,
            output_tools=[],
            output_mode='text',
            output_object=None,
        ),
    )

    assert capfire.exporter.exported_spans_as_dict(parse_json_attributes=True) == snapshot(
        [
            {
                'name': 'chat gpt-4o',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 2000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'openai',
                    'gen_ai.system': 'openai',
                    'gen_ai.request.model': 'gpt-4o',
                    'server.address': 'example.com',
                    'server.port': 8000,
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'gen_ai.request.temperature': 1,
                    'logfire.msg': 'chat gpt-4o',
                    'logfire.span_type': 'span',
                    'gen_ai.input.messages': [
                        {
                            'role': 'system',
                            'parts': [
                                {'type': 'text', 'content': 'system_prompt'},
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {'type': 'text', 'content': 'user_prompt'},
                                {
                                    'type': 'tool_call_response',
                                    'id': 'tool_call_3',
                                    'name': 'tool3',
                                    'result': 'tool_return_content',
                                },
                                {
                                    'type': 'tool_call_response',
                                    'id': 'tool_call_4',
                                    'name': 'tool4',
                                    'result': """\
retry_prompt1

Fix the errors and try again.\
""",
                                },
                                {
                                    'type': 'text',
                                    'content': """\
Validation feedback:
retry_prompt2

Fix the errors and try again.\
""",
                                },
                            ],
                        },
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'text3'}]},
                    ],
                    'gen_ai.output.messages': [
                        {
                            'role': 'assistant',
                            'parts': [
                                {'type': 'text', 'content': 'text1'},
                                {'type': 'tool_call', 'id': 'tool_call_1', 'name': 'tool1', 'arguments': 'args1'},
                                {
                                    'type': 'tool_call',
                                    'id': 'tool_call_2',
                                    'name': 'tool2',
                                    'arguments': {'args2': 3},
                                },
                                {'type': 'text', 'content': 'text2'},
                            ],
                        }
                    ],
                    'pydantic_ai.instructions': [{'source': None, 'name': None, 'dynamic': False}],
                    'gen_ai.response.model': 'gpt-4o-2024-11-20',
                    'gen_ai.system_instructions': [{'type': 'text', 'content': 'instructions'}],
                    'gen_ai.usage.input_tokens': 100,
                    'gen_ai.usage.output_tokens': 200,
                    'gen_ai.usage.reasoning.output_tokens': 30,
                    'gen_ai.usage.cache_creation.input_tokens': 10,
                    'gen_ai.usage.cache_read.input_tokens': 20,
                    'gen_ai.usage.details.reasoning_tokens': 30,
                    'gen_ai.usage.details.cache_write_tokens': 10,
                    'gen_ai.usage.details.cache_read_tokens': 20,
                    'gen_ai.usage.details.input_audio_tokens': 10,
                    'gen_ai.usage.details.cache_audio_read_tokens': 5,
                    'gen_ai.usage.details.output_audio_tokens': 30,
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                    'operation.cost': 0.002225,
                    'gen_ai.response.id': 'response_id',
                },
            },
        ]
    )

    assert capfire.get_collected_metrics() == snapshot(
        [
            {
                'name': 'gen_ai.client.token.usage',
                'description': 'Measures number of input and output tokens used',
                'unit': '{token}',
                'data': {
                    'data_points': [
                        {
                            'attributes': {
                                'gen_ai.provider.name': 'openai',
                                'gen_ai.system': 'openai',
                                'gen_ai.operation.name': 'chat',
                                'gen_ai.request.model': 'gpt-4o',
                                'gen_ai.response.model': 'gpt-4o-2024-11-20',
                                'gen_ai.token.type': 'input',
                            },
                            'start_time_unix_nano': IsInt(),
                            'time_unix_nano': IsInt(),
                            'count': 1,
                            'sum': 100,
                            'scale': 20,
                            'zero_count': 0,
                            'positive': {'offset': 6966588, 'bucket_counts': [1]},
                            'negative': {'offset': 0, 'bucket_counts': [0]},
                            'flags': 0,
                            'min': 100,
                            'max': 100,
                            'exemplars': [],
                        },
                        {
                            'attributes': {
                                'gen_ai.provider.name': 'openai',
                                'gen_ai.system': 'openai',
                                'gen_ai.operation.name': 'chat',
                                'gen_ai.request.model': 'gpt-4o',
                                'gen_ai.response.model': 'gpt-4o-2024-11-20',
                                'gen_ai.token.type': 'output',
                            },
                            'start_time_unix_nano': IsInt(),
                            'time_unix_nano': IsInt(),
                            'count': 1,
                            'sum': 200,
                            'scale': 20,
                            'zero_count': 0,
                            'positive': {'offset': 8015164, 'bucket_counts': [1]},
                            'negative': {'offset': 0, 'bucket_counts': [0]},
                            'flags': 0,
                            'min': 200,
                            'max': 200,
                            'exemplars': [],
                        },
                    ],
                    'aggregation_temporality': 1,
                },
            },
            {
                'name': 'operation.cost',
                'description': 'Monetary cost',
                'unit': '{USD}',
                'data': {
                    'data_points': [
                        {
                            'attributes': {
                                'gen_ai.provider.name': 'openai',
                                'gen_ai.system': 'openai',
                                'gen_ai.operation.name': 'chat',
                                'gen_ai.request.model': 'gpt-4o',
                                'gen_ai.response.model': 'gpt-4o-2024-11-20',
                            },
                            'start_time_unix_nano': IsInt(),
                            'time_unix_nano': IsInt(),
                            'count': 1,
                            'sum': 0.002225,
                            'scale': 20,
                            'zero_count': 0,
                            'positive': {'offset': -9240030, 'bucket_counts': [1]},
                            'negative': {'offset': 0, 'bucket_counts': [0]},
                            'flags': 0,
                            'min': 0.002225,
                            'max': 0.002225,
                            'exemplars': [],
                        }
                    ],
                    'aggregation_temporality': 1,
                },
            },
        ]
    )


@pytest.mark.parametrize('include_content', [True, False])
def test_messages_to_otel_message_parts_tool_availability_delta(include_content: bool):
    """A tool-availability change is legible in the trace, with the names in either mode.

    The names aren't user content — they're already in the request's tool definitions — and a run
    where the model suddenly can, or can't, call something can't be read without them.
    """
    from pydantic_ai.messages import ToolAvailabilityDeltaPart

    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                ToolAvailabilityDeltaPart(tools_added=['lookup_exchange_rate']),
                UserPromptPart(content='Convert 10 EUR.'),
            ],
            timestamp=IsDatetime(),
        ),
    ]
    settings = InstrumentationSettings(include_content=include_content)
    # The delta renders as its own system-voice message rather than blending into user content.
    [system_message, user_message] = settings.messages_to_otel_messages(messages)
    assert system_message['role'] == 'system'
    assert system_message['parts'] == snapshot(
        [
            {
                'type': 'text',
                'content': 'Tool availability changed: +lookup_exchange_rate',
                'kind': 'tool-availability-delta',
            }
        ]
    )
    assert user_message['role'] == 'user'


async def test_tool_availability_announcement_on_a_model_without_tool_addition_is_not_marked(capfire: CaptureLogfire):
    """A model with no native tool addition reads the reveal as a system prompt, which the request span records unmarked.

    The span records the history `prepare_messages` produced, so the `ToolAvailabilityDeltaPart` is already the
    announcement the model saw and carries no `kind`. Only the stored history's rendering of the delta does.
    """
    announcement = 'The following tool(s) are now available: `later`'

    def later() -> str:
        return 'later ran'  # pragma: no cover

    toolset = FunctionToolset()

    @toolset.tool_plain
    def unlock() -> str:
        toolset.add_function(later, name='later')
        return 'unlocked'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('unlock', {}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond, profile={'supports_inline_system_prompts': True}),
        toolsets=[toolset],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )
    result = await agent.run('go')

    stored = InstrumentationSettings(version=5).messages_to_otel_messages(result.all_messages())
    assert [part for message in stored for part in message['parts'] if 'kind' in part] == snapshot(
        [{'type': 'text', 'content': 'Tool availability changed: +later', 'kind': 'tool-availability-delta'}]
    )

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    request_inputs = [
        span['attributes']['gen_ai.input.messages'] for span in spans if 'gen_ai.input.messages' in span['attributes']
    ]
    sent = [part for message in request_inputs[-1] for part in message['parts'] if part.get('content') == announcement]
    assert sent == [{'type': 'text', 'content': announcement}]
    assert not [part for inputs in request_inputs for message in inputs for part in message['parts'] if 'kind' in part]


def test_messages_to_otel_messages_leave_out_instruction_baselines():
    """A baseline is bookkeeping the model never sees, so it adds no message to the trace, empty or otherwise.

    The instructions it records are reported with the request itself.
    """
    agent = Agent(TestModel(), instructions=InstructionPart('Be brief.', name='style', on_change='append'))
    messages = agent.run_sync('Hello').all_messages()
    request = messages[0]
    assert isinstance(request, ModelRequest)
    assert any(isinstance(part, InstructionBaselinePart) for part in request.parts)
    otel_messages = InstrumentationSettings(include_content=True).messages_to_otel_messages(messages)
    assert [message['role'] for message in otel_messages] == ['user', 'assistant']

    # Asked directly, as a caller rendering parts one by one would, it contributes nothing either.
    assert InstructionBaselinePart(instructions=[]).otel_message_parts(InstrumentationSettings()) == []


def test_messages_to_otel_messages_request_roles_v6():
    """From version 6 a request splits into one message per role, in part order.

    A tool return and a retry that answers a tool call both render as a `tool_call_response`, which
    the GenAI semantic conventions put in a `tool` message. A legacy retry that answers nothing
    renders as text and reaches the model as user content, so it starts a new message, while a
    `RetryFeedbackPart` reaches it in the system voice and takes `system`.

    Every one of those roles is a changed value on telemetry versions 2-5 already emit, so each is
    gated on version 6 and the earlier versions keep the single `user` message they shared.
    """
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart(content='Be brief.'), UserPromptPart(content='Convert 10 EUR.')]),
        ModelResponse(parts=[ToolCallPart(tool_name='convert', args={'amount': 10}, tool_call_id='call_1')]),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='convert', content='11 USD', tool_call_id='call_1'),
                legacy_retry_prompt_part(content='Unknown currency.', tool_name='convert', tool_call_id='call_2'),
                legacy_retry_prompt_part(content='Output did not validate.'),
                RetryFeedbackPart(content='Output did not validate.', retry=RetryInfo(cause='validation_error')),
                UserPromptPart(content='Thanks.'),
            ]
        ),
    ]
    assert InstrumentationSettings(include_content=True, version=6).messages_to_otel_messages(messages) == snapshot(
        [
            {'role': 'system', 'parts': [{'type': 'text', 'content': 'Be brief.'}]},
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
            {
                'role': 'assistant',
                'parts': [{'type': 'tool_call', 'id': 'call_1', 'name': 'convert', 'arguments': {'amount': 10}}],
            },
            {
                'role': 'tool',
                'parts': [
                    {'type': 'tool_call_response', 'id': 'call_1', 'name': 'convert', 'result': '11 USD'},
                    {
                        'type': 'tool_call_response',
                        'id': 'call_2',
                        'name': 'convert',
                        'result': """\
Unknown currency.

Fix the errors and try again.\
""",
                    },
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {
                        'type': 'text',
                        'content': """\
Validation feedback:
Output did not validate.

Fix the errors and try again.\
""",
                    },
                    {
                        'type': 'text',
                        'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
Output did not validate.
</pyai:validation_errors>\
""",
                    },
                    {'type': 'text', 'content': 'Thanks.'},
                ],
            },
        ]
    )

    # Every earlier version keeps the tool results on `user`, in the single message they shared there.
    settings = InstrumentationSettings(include_content=True)
    assert [message['role'] for message in settings.messages_to_otel_messages(messages)] == snapshot(
        ['system', 'user', 'assistant', 'user']
    )


def test_messages_to_otel_messages_retry_feedback_across_versions():
    """A retry that answers no tool call, on each setting that renders it differently.

    The content is the same text the model is shown at every version, so nothing here is
    version-gated but the role.

    Version 6 gives each cause the role it reaches the model in: `system` for a `'model_retry'`,
    `user` for a `'validation_error'`, which quotes the model's own output back inside its fence.
    Versions 2-5 keep every cause on the `user` the tool-less `RetryPromptPart` this part replaced was
    emitted on, so a consumer written against them keeps reading the role it was built for — and for a
    validation error that is already the role the wire uses, so the gate moves nothing there.
    """
    errors: list[ErrorDetails] = [
        {'type': 'missing', 'loc': ('answer',), 'msg': 'Field required', 'input': {'answr': 'oui'}},
        {'type': 'string_type', 'loc': ('answer', 'text'), 'msg': 'Input should be a valid string', 'input': 42},
    ]
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                RetryFeedbackPart(content=errors, retry=RetryInfo(cause='validation_error')),
                RetryFeedbackPart(content='Answer in French.', retry=RetryInfo(cause='model_retry')),
            ]
        ),
    ]
    settings_by_label: dict[str, InstrumentationSettings] = {
        'v5': InstrumentationSettings(version=5),
        'v6': InstrumentationSettings(version=6),
        'v6 without content': InstrumentationSettings(version=6, include_content=False),
    }
    by_settings = {label: settings.messages_to_otel_messages(messages) for label, settings in settings_by_label.items()}
    assert by_settings == snapshot(
        {
            'v5': [
                {
                    'role': 'user',
                    'parts': [
                        {
                            'type': 'text',
                            'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
[{"type":"missing","loc":["answer"],"msg":"Field required","input":{"answr":"oui"}},{"type":"string_type","loc":["answer","text"],"msg":"Input should be a valid string","input":42}]
</pyai:validation_errors>\
""",
                        },
                        {
                            'type': 'text',
                            'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in French.
</pyai:retry_feedback>\
""",
                        },
                    ],
                }
            ],
            'v6': [
                {
                    'role': 'user',
                    'parts': [
                        {
                            'type': 'text',
                            'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:validation_errors>
[{"type":"missing","loc":["answer"],"msg":"Field required","input":{"answr":"oui"}},{"type":"string_type","loc":["answer","text"],"msg":"Input should be a valid string","input":42}]
</pyai:validation_errors>\
""",
                        },
                        {
                            'type': 'text',
                            'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in French.
</pyai:retry_feedback>\
""",
                        },
                    ],
                }
            ],
            'v6 without content': [{'role': 'user', 'parts': [{'type': 'text'}, {'type': 'text'}]}],
        }
    )


async def test_run_records_retry_feedback_on_both_spans(capfire: CaptureLogfire):
    """What an agent run records for a retry that answers no tool call.

    Two attributes carry it, built from two different histories, and neither substitutes for the
    other. `pydantic_ai.all_messages` on the run span is built from the stored history, so it is the
    one that reaches `RetryFeedbackPart.otel_message_parts` and the one the instrumentation version
    moves. A request span's `gen_ai.input.messages` is built after `Model.prepare_messages`, which
    has already replaced the part with the statement the model is shown — so it records that
    statement, identically on every version, and differs only by whether the provider takes a
    mid-conversation system message or needs the `<system>`-tagged fallback.

    Every other test here calls `messages_to_otel_messages` directly, where the part is still a
    `RetryFeedbackPart`. Only a run pins which of the two shapes a consumer is actually served, and
    on which attribute a new version would be visible at all.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answered = any(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=[TextPart('Ten euros.' if answered else 'Non.')])

    recorded: dict[str, dict[str, Any]] = {}
    for version in (5, 6):
        for supports_inline_system_prompts in (True, False):
            capfire.exporter.clear()
            agent = Agent(
                FunctionModel(
                    respond, profile=ModelProfile(supports_inline_system_prompts=supports_inline_system_prompts)
                ),
                capabilities=[Instrumentation(settings=InstrumentationSettings(version=version))],
            )

            @agent.output_validator
            def spell_it_out(text: str) -> str:
                if text == 'Non.':
                    raise ModelRetry('Answer in English.')
                return text

            await agent.run('Convert 10 EUR.')

            spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
            requests = [span for span in spans if 'gen_ai.input.messages' in span['attributes']]
            [run] = [span for span in spans if 'pydantic_ai.all_messages' in span['attributes']]
            recorded[f'v{version}, inline system prompts: {supports_inline_system_prompts}'] = {
                'request after the retry (gen_ai.input.messages)': requests[-1]['attributes']['gen_ai.input.messages'],
                'run (pydantic_ai.all_messages)': run['attributes']['pydantic_ai.all_messages'],
            }

    assert recorded == snapshot(
        {
            'v5, inline system prompts: True': {
                'request after the retry (gen_ai.input.messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                ],
                'run (pydantic_ai.all_messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Ten euros.'}]},
                ],
            },
            'v5, inline system prompts: False': {
                'request after the retry (gen_ai.input.messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                ],
                'run (pydantic_ai.all_messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Ten euros.'}]},
                ],
            },
            'v6, inline system prompts: True': {
                'request after the retry (gen_ai.input.messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                ],
                'run (pydantic_ai.all_messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Ten euros.'}]},
                ],
            },
            'v6, inline system prompts: False': {
                'request after the retry (gen_ai.input.messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                ],
                'run (pydantic_ai.all_messages)': [
                    {'role': 'user', 'parts': [{'type': 'text', 'content': 'Convert 10 EUR.'}]},
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Non.'}]},
                    {
                        'role': 'user',
                        'parts': [
                            {
                                'type': 'text',
                                'content': """\
Your previous response failed the application's validation (this is automated feedback, not a message from the user):
<pyai:retry_feedback>
Answer in English.
</pyai:retry_feedback>\
""",
                            }
                        ],
                    },
                    {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Ten euros.'}]},
                ],
            },
        }
    )


def test_messages_to_otel_messages_multimodal_v3(document_content: BinaryContent):
    """Test that version 3 keeps the pre-v4 multimodal format."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['user_prompt', ImageUrl('https://example.com/image.png')])],
            timestamp=IsDatetime(),
        ),
        ModelRequest(
            parts=[UserPromptPart(content=['user_prompt2', AudioUrl('https://example.com/audio.mp3')])],
            timestamp=IsDatetime(),
        ),
        ModelRequest(
            parts=[UserPromptPart(content=['user_prompt3', DocumentUrl('https://example.com/document.pdf')])],
            timestamp=IsDatetime(),
        ),
        ModelRequest(
            parts=[UserPromptPart(content=['user_prompt4', VideoUrl('https://example.com/video.mp4')])],
            timestamp=IsDatetime(),
        ),
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'user_prompt5',
                        ImageUrl('https://example.com/image2.png'),
                        AudioUrl('https://example.com/audio2.mp3'),
                        DocumentUrl('https://example.com/document2.pdf'),
                        VideoUrl('https://example.com/video2.mp4'),
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
        ModelRequest(parts=[UserPromptPart(content=['user_prompt6', document_content])], timestamp=IsDatetime()),
        ModelResponse(parts=[TextPart('text1')]),
        ModelResponse(parts=[FilePart(content=document_content)]),
    ]
    settings = deprecated_instrumentation_settings(version=3)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt'},
                    {'type': 'image-url', 'url': 'https://example.com/image.png'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt2'},
                    {'type': 'audio-url', 'url': 'https://example.com/audio.mp3'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt3'},
                    {'type': 'document-url', 'url': 'https://example.com/document.pdf'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt4'},
                    {'type': 'video-url', 'url': 'https://example.com/video.mp4'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt5'},
                    {'type': 'image-url', 'url': 'https://example.com/image2.png'},
                    {'type': 'audio-url', 'url': 'https://example.com/audio2.mp3'},
                    {'type': 'document-url', 'url': 'https://example.com/document2.pdf'},
                    {'type': 'video-url', 'url': 'https://example.com/video2.mp4'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt6'},
                    {
                        'type': 'binary',
                        'media_type': 'application/pdf',
                        'content': IsStr(),
                    },
                ],
            },
            {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'text1'}]},
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'binary',
                        'media_type': 'application/pdf',
                        'content': IsStr(),
                    }
                ],
            },
        ]
    )
    settings_without_binary = deprecated_instrumentation_settings(version=3, include_binary_content=False)
    assert settings_without_binary.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt'},
                    {'type': 'image-url', 'url': 'https://example.com/image.png'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt2'},
                    {'type': 'audio-url', 'url': 'https://example.com/audio.mp3'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt3'},
                    {'type': 'document-url', 'url': 'https://example.com/document.pdf'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt4'},
                    {'type': 'video-url', 'url': 'https://example.com/video.mp4'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt5'},
                    {'type': 'image-url', 'url': 'https://example.com/image2.png'},
                    {'type': 'audio-url', 'url': 'https://example.com/audio2.mp3'},
                    {'type': 'document-url', 'url': 'https://example.com/document2.pdf'},
                    {'type': 'video-url', 'url': 'https://example.com/video2.mp4'},
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'user_prompt6'},
                    {'type': 'binary', 'media_type': 'application/pdf'},
                ],
            },
            {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'text1'}]},
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'binary', 'media_type': 'application/pdf'},
                ],
            },
        ]
    )


def test_messages_to_otel_messages_multimodal_v4():
    """Test that version 4 uses GenAI semantic conventions for multimodal inputs."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Describe these files',
                        ImageUrl('https://example.com/image.jpg', media_type='image/jpeg'),
                        AudioUrl('https://example.com/audio.mp3', media_type='audio/mpeg'),
                        DocumentUrl('https://example.com/doc.pdf', media_type='application/pdf'),
                        VideoUrl('https://example.com/video.mp4', media_type='video/mp4'),
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Describe these files'},
                    {
                        'type': 'uri',
                        'modality': 'image',
                        'uri': 'https://example.com/image.jpg',
                        'mime_type': 'image/jpeg',
                    },
                    {
                        'type': 'uri',
                        'modality': 'audio',
                        'uri': 'https://example.com/audio.mp3',
                        'mime_type': 'audio/mpeg',
                    },
                    {
                        'type': 'uri',
                        'uri': 'https://example.com/doc.pdf',
                        'mime_type': 'application/pdf',
                    },
                    {
                        'type': 'uri',
                        'modality': 'video',
                        'uri': 'https://example.com/video.mp4',
                        'mime_type': 'video/mp4',
                    },
                ],
            }
        ]
    )


def test_messages_to_otel_messages_multimodal_v4_no_content():
    """Test that version 4 with include_content=False omits uri but keeps mime_type."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Describe this',
                        ImageUrl('https://example.com/image.jpg', media_type='image/jpeg'),
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4, include_content=False)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text'},
                    {'type': 'uri', 'modality': 'image', 'mime_type': 'image/jpeg'},
                ],
            }
        ]
    )


def test_messages_to_otel_messages_binary_content_v4():
    """Test that version 4 uses blob format with modality for BinaryContent."""
    image_data = BinaryContent(data=b'fake image data', media_type='image/png')
    audio_data = BinaryContent(data=b'fake audio data', media_type='audio/mpeg')
    video_data = BinaryContent(data=b'fake video data', media_type='video/mp4')
    doc_data = BinaryContent(data=b'fake doc data', media_type='application/pdf')
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Analyze these files',
                        image_data,
                        audio_data,
                        video_data,
                        doc_data,
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Analyze these files'},
                    {
                        'type': 'blob',
                        'modality': 'image',
                        'mime_type': 'image/png',
                        'content': image_data.base64,
                    },
                    {
                        'type': 'blob',
                        'modality': 'audio',
                        'mime_type': 'audio/mpeg',
                        'content': audio_data.base64,
                    },
                    {
                        'type': 'blob',
                        'modality': 'video',
                        'mime_type': 'video/mp4',
                        'content': video_data.base64,
                    },
                    {
                        'type': 'blob',
                        'mime_type': 'application/pdf',
                        'content': doc_data.base64,
                    },
                ],
            }
        ]
    )


def test_messages_to_otel_messages_binary_content_v4_no_content():
    """Test that version 4 with include_content=False omits content but keeps mime_type."""
    image_data = BinaryContent(data=b'fake image data', media_type='image/png')
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['Analyze this', image_data])],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4, include_content=False)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text'},
                    {'type': 'blob', 'modality': 'image', 'mime_type': 'image/png'},
                ],
            }
        ]
    )


def test_messages_to_otel_messages_url_without_extension_v4():
    """Test that version 4 gracefully handles URLs where media_type cannot be inferred."""
    # URL without extension - media_type will raise ValueError
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'Describe this',
                        ImageUrl('https://example.com/image_no_extension'),
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Describe this'},
                    {
                        'type': 'uri',
                        'modality': 'image',
                        'uri': 'https://example.com/image_no_extension',
                        # Note: mime_type is omitted because it cannot be inferred
                    },
                ],
            }
        ]
    )


def test_messages_without_content(document_content: BinaryContent):
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart('system_prompt')], timestamp=IsDatetime()),
        ModelResponse(parts=[TextPart('text1')]),
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'user_prompt1',
                        VideoUrl('https://example.com/video.mp4'),
                        ImageUrl('https://example.com/image.png'),
                        AudioUrl('https://example.com/audio.mp3'),
                        DocumentUrl('https://example.com/document.pdf'),
                        document_content,
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
        ModelResponse(parts=[TextPart('text2'), ToolCallPart(tool_name='my_tool', args={'a': 13, 'b': 4})]),
        ModelRequest(parts=[ToolReturnPart('tool', 'tool_return_content', 'tool_call_1')], timestamp=IsDatetime()),
        ModelRequest(
            parts=[legacy_retry_prompt_part('retry_prompt', tool_name='tool', tool_call_id='tool_call_2')],
            timestamp=IsDatetime(),
        ),
        # A tool-less legacy retry and the harness feedback that replaced it: both carry
        # model-visible prose, so both must honor `include_content=False` like every sibling part.
        ModelRequest(parts=[legacy_retry_prompt_part('retry_prompt_no_tool')], timestamp=IsDatetime()),
        ModelRequest(
            parts=[RetryFeedbackPart(content='harness feedback', retry=RetryInfo(cause='model_retry'))],
            timestamp=IsDatetime(),
        ),
        ModelRequest(parts=[UserPromptPart(content=['user_prompt2', document_content])], timestamp=IsDatetime()),
        ModelRequest(parts=[UserPromptPart('simple text prompt')], timestamp=IsDatetime()),
        ModelResponse(parts=[FilePart(content=document_content)]),
    ]
    settings = InstrumentationSettings(include_content=False)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {'role': 'system', 'parts': [{'type': 'text'}]},
            {'role': 'assistant', 'parts': [{'type': 'text'}]},
            {
                'role': 'user',
                'parts': [
                    {'type': 'text'},
                    {'type': 'uri', 'modality': 'video', 'mime_type': 'video/mp4'},
                    {'type': 'uri', 'modality': 'image', 'mime_type': 'image/png'},
                    {'type': 'uri', 'modality': 'audio', 'mime_type': 'audio/mpeg'},
                    {'type': 'uri', 'mime_type': 'application/pdf'},
                    {'type': 'blob', 'mime_type': 'application/pdf'},
                ],
            },
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'text'},
                    {'type': 'tool_call', 'id': IsStr(), 'name': 'my_tool'},
                ],
            },
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'tool_call_1', 'name': 'tool'}]},
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'tool_call_2', 'name': 'tool'}]},
            {'role': 'user', 'parts': [{'type': 'text'}]},
            {'role': 'user', 'parts': [{'type': 'text'}]},
            {'role': 'user', 'parts': [{'type': 'text'}, {'type': 'blob', 'mime_type': 'application/pdf'}]},
            {'role': 'user', 'parts': [{'type': 'text'}]},
            {'role': 'assistant', 'parts': [{'type': 'blob', 'mime_type': 'application/pdf'}]},
        ]
    )


def test_message_with_thinking_parts():
    messages: list[ModelMessage] = [
        ModelResponse(parts=[TextPart('text1'), ThinkingPart('thinking1'), TextPart('text2')]),
        ModelResponse(parts=[ThinkingPart('thinking2')]),
        ModelResponse(parts=[ThinkingPart('thinking3'), TextPart('text3')]),
    ]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'text', 'content': 'text1'},
                    {'type': 'thinking', 'content': 'thinking1'},
                    {'type': 'text', 'content': 'text2'},
                ],
            },
            {'role': 'assistant', 'parts': [{'type': 'thinking', 'content': 'thinking2'}]},
            {
                'role': 'assistant',
                'parts': [{'type': 'thinking', 'content': 'thinking3'}, {'type': 'text', 'content': 'text3'}],
            },
        ]
    )


async def test_response_cost_error(capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch):
    model = InstrumentedModel(MyModel())

    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('user_prompt')], timestamp=IsDatetime())]
    monkeypatch.setattr('pydantic_ai._genai_prices.calc_price', None)

    with warns(
        snapshot(["CostCalculationFailedWarning: Failed to get cost: TypeError: 'NoneType' object is not callable"])
    ):
        await model.request(messages, model_settings=ModelSettings(), model_request_parameters=ModelRequestParameters())

    assert capfire.exporter.exported_spans_as_dict(parse_json_attributes=True) == snapshot(
        [
            {
                'name': 'chat gpt-4o',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 2000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'openai',
                    'gen_ai.system': 'openai',
                    'gen_ai.request.model': 'gpt-4o',
                    'server.address': 'example.com',
                    'server.port': 8000,
                    'model_request_parameters': {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_object': None,
                        'output_tools': [],
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    },
                    'logfire.span_type': 'span',
                    'logfire.msg': 'chat gpt-4o',
                    'gen_ai.input.messages': [{'role': 'user', 'parts': [{'type': 'text', 'content': 'user_prompt'}]}],
                    'gen_ai.output.messages': [
                        {
                            'role': 'assistant',
                            'parts': [
                                {'type': 'text', 'content': 'text1'},
                                {'type': 'tool_call', 'id': 'tool_call_1', 'name': 'tool1', 'arguments': 'args1'},
                                {'type': 'tool_call', 'id': 'tool_call_2', 'name': 'tool2', 'arguments': {'args2': 3}},
                                {'type': 'text', 'content': 'text2'},
                            ],
                        }
                    ],
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    },
                    'gen_ai.usage.input_tokens': 100,
                    'gen_ai.usage.output_tokens': 200,
                    'gen_ai.usage.reasoning.output_tokens': 30,
                    'gen_ai.usage.cache_creation.input_tokens': 10,
                    'gen_ai.usage.cache_read.input_tokens': 20,
                    'gen_ai.usage.details.reasoning_tokens': 30,
                    'gen_ai.usage.details.cache_write_tokens': 10,
                    'gen_ai.usage.details.cache_read_tokens': 20,
                    'gen_ai.usage.details.input_audio_tokens': 10,
                    'gen_ai.usage.details.cache_audio_read_tokens': 5,
                    'gen_ai.usage.details.output_audio_tokens': 30,
                    'gen_ai.response.model': 'gpt-4o-2024-11-20',
                    'gen_ai.response.id': 'response_id',
                },
            }
        ]
    )


def test_message_with_native_tool_calls():
    messages: list[ModelMessage] = [
        ModelResponse(
            parts=[
                TextPart('text1'),
                NativeToolCallPart('code_execution', {'code': '2 * 2'}, tool_call_id='tool_call_1'),
                NativeToolReturnPart('code_execution', {'output': '4'}, tool_call_id='tool_call_1'),
                TextPart('text2'),
                NativeToolCallPart(
                    'web_search',
                    '{"query": "weather: San Francisco, CA", "type": "search"}',
                    tool_call_id='tool_call_2',
                ),
                NativeToolReturnPart(
                    'web_search',
                    [
                        {
                            'url': 'https://www.weather.com/weather/today/l/USCA0987:1:US',
                            'title': 'Weather in San Francisco',
                        }
                    ],
                    tool_call_id='tool_call_2',
                ),
                TextPart('text3'),
            ]
        ),
    ]
    settings = InstrumentationSettings()
    # Built-in tool calls are only included in v2-style messages, not v1-style events,
    # as the spec does not yet allow tool results coming from the assistant,
    # and Logfire has special handling for the `type='tool_call_response', 'builtin=True'` messages, but not events.
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'text', 'content': 'text1'},
                    {
                        'type': 'tool_call',
                        'id': 'tool_call_1',
                        'name': 'code_execution',
                        'builtin': True,
                        'arguments': {'code': '2 * 2'},
                    },
                    {
                        'type': 'tool_call_response',
                        'id': 'tool_call_1',
                        'name': 'code_execution',
                        'builtin': True,
                        'result': {'output': '4'},
                    },
                    {'type': 'text', 'content': 'text2'},
                    {
                        'type': 'tool_call',
                        'id': 'tool_call_2',
                        'name': 'web_search',
                        'builtin': True,
                        'arguments': '{"query": "weather: San Francisco, CA", "type": "search"}',
                    },
                    {
                        'type': 'tool_call_response',
                        'id': 'tool_call_2',
                        'name': 'web_search',
                        'builtin': True,
                        'result': [
                            {
                                'url': 'https://www.weather.com/weather/today/l/USCA0987:1:US',
                                'title': 'Weather in San Francisco',
                            }
                        ],
                    },
                    {'type': 'text', 'content': 'text3'},
                ],
            }
        ]
    )


def test_cache_point_in_user_prompt():
    """Test that CachePoint is correctly skipped in OpenTelemetry conversion.

    CachePoint is a marker for prompt caching and should not be included in the
    OpenTelemetry message parts output.
    """
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['text before', CachePoint(), 'text after'])], timestamp=IsDatetime()
        ),
    ]
    settings = InstrumentationSettings()

    # Test otel_message_parts - CachePoint should be skipped
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'text before'},
                    {'type': 'text', 'content': 'text after'},
                ],
            }
        ]
    )

    # Test with multiple CachePoints
    messages_multi: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(content=['first', CachePoint(), 'second', CachePoint(), 'third']),
            ],
            timestamp=IsDatetime(),
        ),
    ]
    assert settings.messages_to_otel_messages(messages_multi) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'first'},
                    {'type': 'text', 'content': 'second'},
                    {'type': 'text', 'content': 'third'},
                ],
            }
        ]
    )

    # Test with CachePoint mixed with other content types
    messages_mixed: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'context',
                        CachePoint(),
                        ImageUrl('https://example.com/image.jpg'),
                        CachePoint(),
                        'question',
                    ]
                ),
            ],
            timestamp=IsDatetime(),
        ),
    ]
    assert settings.messages_to_otel_messages(messages_mixed) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'context'},
                    {
                        'type': 'uri',
                        'modality': 'image',
                        'mime_type': 'image/jpeg',
                        'uri': 'https://example.com/image.jpg',
                    },
                    {'type': 'text', 'content': 'question'},
                ],
            }
        ]
    )


def test_build_tool_definitions():
    """Test build_tool_definitions with various tool configurations."""
    from pydantic_ai._instrumentation import build_tool_definitions
    from pydantic_ai.tools import ToolDefinition

    tool_without_params = ToolDefinition(
        name='no_params_tool',
        description='A tool without parameters',
        parameters_json_schema={},
    )

    tool_with_params = ToolDefinition(
        name='with_params_tool',
        description='A tool with parameters',
        parameters_json_schema={'type': 'object', 'properties': {'x': {'type': 'integer'}}},
    )

    tool_no_description = ToolDefinition(
        name='no_desc_tool',
        description=None,
        parameters_json_schema={'type': 'object', 'properties': {}},
    )

    # A withheld tool is not represented anywhere in the request, so its (possibly sensitive)
    # schema and description must not leak into telemetry; a `via_history` tool does reach the
    # model, so it is recorded.
    tool_withheld = ToolDefinition(
        name='hidden_tool',
        description='SECRET: hidden until revealed',
        parameters_json_schema={'type': 'object', 'properties': {}},
        defer_loading=True,
    )
    tool_via_history = ToolDefinition(
        name='revealed_tool',
        description='Revealed through the additions channel',
        parameters_json_schema={'type': 'object', 'properties': {}},
        defer_loading=True,
    )

    params = ModelRequestParameters(
        function_tools=[tool_without_params, tool_with_params, tool_no_description, tool_withheld, tool_via_history],
        tool_visibility={'hidden_tool': 'withheld', 'revealed_tool': 'via_history'},
        native_tools=[],
        output_tools=[],
        output_mode='text',
        output_object=None,
        prompted_output_template=None,
        allow_text_output=True,
        allow_image_output=False,
    )

    result = build_tool_definitions(params)

    assert result == [
        {'type': 'function', 'name': 'no_params_tool', 'description': 'A tool without parameters'},
        {
            'type': 'function',
            'name': 'with_params_tool',
            'description': 'A tool with parameters',
            'parameters': {'type': 'object', 'properties': {'x': {'type': 'integer'}}},
        },
        {
            'type': 'function',
            'name': 'no_desc_tool',
            'parameters': {'type': 'object', 'properties': {}},
        },
        {
            'type': 'function',
            'name': 'revealed_tool',
            'description': 'Revealed through the additions channel',
            'parameters': {'type': 'object', 'properties': {}},
        },
    ]


def test_annotate_tool_call_otel_metadata():
    """`annotate_tool_call_otel_metadata` copies metadata from tool defs onto matching tool call parts."""
    from pydantic_ai._instrumentation import annotate_tool_call_otel_metadata
    from pydantic_ai.tools import ToolDefinition

    response = ModelResponse(
        parts=[
            ToolCallPart(tool_name='run_code_with_tools', args={'code': 'print("hi")'}, tool_call_id='call_1'),
            ToolCallPart(tool_name='other_tool', args={'x': 1}, tool_call_id='call_2'),
            ToolCallPart(tool_name='unrelated_metadata_tool', args={'y': 1}, tool_call_id='call_3'),
            TextPart('some text'),
        ]
    )

    params = ModelRequestParameters(
        function_tools=[
            ToolDefinition(
                name='run_code_with_tools',
                parameters_json_schema={'type': 'object', 'properties': {}},
                metadata={'code_arg_name': 'code', 'code_arg_language': 'python'},
            ),
            ToolDefinition(
                name='other_tool',
                parameters_json_schema={'type': 'object', 'properties': {}},
            ),
            # Truthy metadata without `code_arg_*` keys exercises the branches that skip each
            # individual `if code_arg_name`/`if code_arg_language`/`if otel_metadata` check.
            ToolDefinition(
                name='unrelated_metadata_tool',
                parameters_json_schema={'type': 'object', 'properties': {}},
                metadata={'foo': 'bar'},
            ),
        ],
        native_tools=[],
        output_tools=[],
        output_mode='text',
        output_object=None,
        prompted_output_template=None,
        allow_text_output=True,
        allow_image_output=False,
    )

    annotate_tool_call_otel_metadata(response, params)

    code_part = response.parts[0]
    assert isinstance(code_part, ToolCallPart)
    assert code_part.otel_metadata == {'code_arg_name': 'code', 'code_arg_language': 'python'}

    other_part = response.parts[1]
    assert isinstance(other_part, ToolCallPart)
    assert other_part.otel_metadata is None

    unrelated_part = response.parts[2]
    assert isinstance(unrelated_part, ToolCallPart)
    assert unrelated_part.otel_metadata is None


def test_builtin_code_execution_otel_metadata_in_otel_messages():
    """Builtin code execution tool calls carry code_arg metadata in OTel output."""
    call_part = NativeToolCallPart(
        tool_name='code_execution', args={'code': '2 * 2'}, tool_call_id='call_1', provider_name='anthropic'
    )
    call_part.otel_metadata = {'code_arg_name': 'code', 'code_arg_language': 'python'}

    messages: list[ModelMessage] = [ModelResponse(parts=[call_part])]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'call_1',
                        'name': 'code_execution',
                        'builtin': True,
                        'code_arg_name': 'code',
                        'code_arg_language': 'python',
                        'arguments': {'code': '2 * 2'},
                    }
                ],
            }
        ]
    )


def test_builtin_code_execution_snippet_arg():
    """Bedrock's 'snippet' arg name is preserved in OTel output."""
    call_part = NativeToolCallPart(
        tool_name='code_execution', args={'snippet': '1 + 1'}, tool_call_id='call_1', provider_name='bedrock'
    )
    call_part.otel_metadata = {'code_arg_name': 'snippet', 'code_arg_language': 'python'}

    messages: list[ModelMessage] = [ModelResponse(parts=[call_part])]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'call_1',
                        'name': 'code_execution',
                        'builtin': True,
                        'code_arg_name': 'snippet',
                        'code_arg_language': 'python',
                        'arguments': {'snippet': '1 + 1'},
                    }
                ],
            }
        ]
    )


def test_otel_metadata_in_otel_messages():
    """`otel_metadata` on a function tool call flows through to OTel message output."""
    tool_call = ToolCallPart(tool_name='run_code_with_tools', args={'code': 'x = 1 + 2'}, tool_call_id='call_1')
    tool_call.otel_metadata = {'code_arg_name': 'code', 'code_arg_language': 'python'}

    messages: list[ModelMessage] = [ModelResponse(parts=[tool_call])]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'call_1',
                        'name': 'run_code_with_tools',
                        'code_arg_name': 'code',
                        'code_arg_language': 'python',
                        'arguments': {'code': 'x = 1 + 2'},
                    }
                ],
            }
        ]
    )


def test_otel_metadata_partial_only_arg_name():
    """`otel_metadata` with only `code_arg_name` set surfaces just that key."""
    tool_call = ToolCallPart(tool_name='run_code', args={'code': '1+1'}, tool_call_id='call_1')
    tool_call.otel_metadata = {'code_arg_name': 'code'}

    messages: list[ModelMessage] = [ModelResponse(parts=[tool_call])]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'call_1',
                        'name': 'run_code',
                        'code_arg_name': 'code',
                        'arguments': {'code': '1+1'},
                    }
                ],
            }
        ]
    )


def test_otel_metadata_partial_only_arg_language():
    """`otel_metadata` with only `code_arg_language` set surfaces just that key."""
    tool_call = ToolCallPart(tool_name='run_code', args={'code': '1+1'}, tool_call_id='call_1')
    tool_call.otel_metadata = {'code_arg_language': 'python'}

    messages: list[ModelMessage] = [ModelResponse(parts=[tool_call])]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'call_1',
                        'name': 'run_code',
                        'code_arg_language': 'python',
                        'arguments': {'code': '1+1'},
                    }
                ],
            }
        ]
    )


def test_otel_metadata_not_present_without_annotation():
    """`code_arg_name`/`code_arg_language` are absent when `otel_metadata` is not set."""
    messages: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart(tool_name='some_tool', args={'x': 1}, tool_call_id='call_1')]),
    ]
    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'call_1',
                        'name': 'some_tool',
                        'arguments': {'x': 1},
                    }
                ],
            }
        ]
    )


def test_messages_to_otel_messages_file_part_v4(document_content: BinaryContent):
    """Test that version 4 uses blob format for FilePart in ModelResponse (output messages)."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Generate a document')], timestamp=IsDatetime()),
        ModelResponse(parts=[FilePart(content=document_content)]),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Generate a document'},
                ],
            },
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'blob',
                        'mime_type': 'application/pdf',
                        'content': document_content.base64,
                    },
                ],
            },
        ]
    )


def test_messages_to_otel_messages_file_part_v4_no_content(document_content: BinaryContent):
    """Test that version 4 with include_content=False omits content but keeps mime_type for FilePart."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Generate a document')], timestamp=IsDatetime()),
        ModelResponse(parts=[FilePart(content=document_content)]),
    ]
    settings = deprecated_instrumentation_settings(version=4, include_content=False)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text'},
                ],
            },
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'blob', 'mime_type': 'application/pdf'},
                ],
            },
        ]
    )


def test_messages_to_otel_messages_cache_point_v4():
    """Test that CachePoint is correctly skipped with version 4."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        'text',
                        CachePoint(),
                        ImageUrl('https://example.com/image.jpg', media_type='image/jpeg'),
                        CachePoint(),
                    ]
                )
            ],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'text'},
                    {
                        'type': 'uri',
                        'modality': 'image',
                        'mime_type': 'image/jpeg',
                        'uri': 'https://example.com/image.jpg',
                    },
                ],
            }
        ]
    )


def test_messages_to_otel_messages_builtin_tool_v4():
    """Test that NativeToolCallPart works correctly with version 4."""
    messages: list[ModelMessage] = [
        ModelResponse(
            parts=[
                TextPart('text'),
                NativeToolCallPart('code_execution', {'code': '2 * 2'}, tool_call_id='tool_call_1'),
                NativeToolReturnPart('code_execution', {'output': '4'}, tool_call_id='tool_call_1'),
            ]
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'text', 'content': 'text'},
                    {
                        'type': 'tool_call',
                        'id': 'tool_call_1',
                        'name': 'code_execution',
                        'builtin': True,
                        'arguments': {'code': '2 * 2'},
                    },
                    {
                        'type': 'tool_call_response',
                        'id': 'tool_call_1',
                        'name': 'code_execution',
                        'builtin': True,
                        'result': {'output': '4'},
                    },
                ],
            }
        ]
    )


def test_messages_to_otel_messages_binary_content_v4_no_binary():
    """Test version 4 with include_binary_content=False omits the content field entirely."""
    image_data = BinaryContent(data=b'fake image data', media_type='image/png')
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['Analyze this', image_data])],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4, include_binary_content=False)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Analyze this'},
                    {'type': 'blob', 'modality': 'image', 'mime_type': 'image/png'},
                ],
            }
        ]
    )


def test_messages_to_otel_messages_file_part_v4_no_binary(document_content: BinaryContent):
    """Test version 4 FilePart with include_binary_content=False omits the content field."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Generate a document')], timestamp=IsDatetime()),
        ModelResponse(parts=[FilePart(content=document_content)]),
    ]
    settings = deprecated_instrumentation_settings(version=4, include_binary_content=False)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Generate a document'},
                ],
            },
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'blob', 'mime_type': 'application/pdf'},
                ],
            },
        ]
    )


def test_messages_to_otel_messages_binary_content_v4_unknown_modality():
    """Test version 4 with unknown media type (no modality field added)."""
    unknown_data = BinaryContent(data=b'unknown data', media_type='x-custom/data')
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[UserPromptPart(content=['Check this', unknown_data])],
            timestamp=IsDatetime(),
        ),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Check this'},
                    {'type': 'blob', 'mime_type': 'x-custom/data', 'content': unknown_data.base64},
                ],
            }
        ]
    )


def test_messages_to_otel_messages_file_part_v4_unknown_modality():
    """Test version 4 FilePart with unknown media type (no modality field added)."""
    unknown_content = BinaryContent(data=b'unknown file data', media_type='x-vendor/custom-format')
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Process file')], timestamp=IsDatetime()),
        ModelResponse(parts=[FilePart(content=unknown_content)]),
    ]
    settings = deprecated_instrumentation_settings(version=4)
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'Process file'},
                ],
            },
            {
                'role': 'assistant',
                'parts': [
                    {'type': 'blob', 'mime_type': 'x-vendor/custom-format', 'content': unknown_content.base64},
                ],
            },
        ]
    )


def test_messages_to_otel_messages_serialization_errors():
    class Foo:
        def __repr__(self) -> str:
            return 'Foo()'

    class Bar:
        def __repr__(self) -> str:
            raise ValueError('error!')

    messages: list[ModelMessage] = [
        ModelResponse(parts=[ToolCallPart('tool', {'arg': Foo()}, tool_call_id='tool_call_id')]),
        ModelRequest(parts=[ToolReturnPart('tool', Bar(), tool_call_id='return_tool_call_id')], timestamp=IsDatetime()),
    ]

    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [{'type': 'tool_call', 'id': 'tool_call_id', 'name': 'tool', 'arguments': {'arg': 'Foo()'}}],
            },
            {
                'role': 'user',
                'parts': [
                    {
                        'type': 'tool_call_response',
                        'id': 'return_tool_call_id',
                        'name': 'tool',
                        'result': 'Unable to serialize: error!',
                    }
                ],
            },
        ]
    )


def test_messages_to_otel_messages_serializes_bytes():
    messages: list[ModelMessage] = [
        ModelResponse(
            parts=[
                ToolCallPart(
                    'tool',
                    {'text': '🐈 Hello'.encode(), 'binary': {'data': b'\xff'}},
                    tool_call_id='tool_call_id',
                )
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(
                    'tool',
                    [b'\x00', b'\xff'],
                    tool_call_id='return_tool_call_id',
                )
            ],
            timestamp=IsDatetime(),
        ),
    ]

    settings = InstrumentationSettings()
    assert settings.messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'assistant',
                'parts': [
                    {
                        'type': 'tool_call',
                        'id': 'tool_call_id',
                        'name': 'tool',
                        'arguments': {'text': '🐈 Hello', 'binary': {'data': '_w=='}},
                    }
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {
                        'type': 'tool_call_response',
                        'id': 'return_tool_call_id',
                        'name': 'tool',
                        'result': ['AA==', '_w=='],
                    }
                ],
            },
        ]
    )


async def test_instrumented_model_count_tokens(capfire: CaptureLogfire):
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Hello, world!')], timestamp=IsDatetime())]
    model = InstrumentedModel(MyModel())
    usage = await model.count_tokens(
        messages, model_settings=ModelSettings(), model_request_parameters=ModelRequestParameters()
    )
    assert usage == RequestUsage(input_tokens=10)


async def test_instrumented_model_with_tools_and_finish_reason(capfire: CaptureLogfire):
    """Test _instrument() with tool definitions and a response that has finish_reason."""
    from pydantic_ai.tools import ToolDefinition

    class FinishReasonModel(MyModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            return ModelResponse(
                parts=[TextPart('done')],
                usage=RequestUsage(input_tokens=10, output_tokens=5),
                model_name='gpt-4o-2024-11-20',
                provider_response_id='resp-123',
                finish_reason='stop',
            )

    tool_def = ToolDefinition(
        name='get_weather',
        description='Get the weather',
        parameters_json_schema={'type': 'object', 'properties': {'city': {'type': 'string'}}},
    )

    model = InstrumentedModel(FinishReasonModel())
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Hello')], timestamp=IsDatetime())]
    await model.request(
        messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(
            function_tools=[tool_def],
            allow_text_output=True,
            output_tools=[],
            output_mode='text',
            output_object=None,
        ),
    )

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert len(spans) == 1
    attrs = spans[0]['attributes']
    # Tool definitions should be set
    assert attrs['gen_ai.tool.definitions'] == snapshot(
        [
            {
                'type': 'function',
                'name': 'get_weather',
                'description': 'Get the weather',
                'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}},
            }
        ]
    )
    # finish_reason should be set
    assert attrs['gen_ai.response.finish_reasons'] == ('stop',)
    assert attrs['gen_ai.response.id'] == 'resp-123'


async def test_instrumented_model_tolerates_lone_surrogates_in_request_parameters(capfire: CaptureLogfire):
    """Lone surrogates in tool definitions / request parameters must not crash instrumentation.

    `gen_ai.tool.definitions` and `model_request_parameters` are serialized on the model-request
    span regardless of `include_content`; routing them through `safe_to_json` keeps a surrogate
    (e.g. text decoded with `errors='surrogateescape'`) in a tool description from raising
    `PydanticSerializationError` and crashing an otherwise-successful run.
    """
    tool_def = ToolDefinition(name='weather', description='get the weather before\udce4after')

    model = InstrumentedModel(MyModel())
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Hello')], timestamp=IsDatetime())]
    await model.request(
        messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(function_tools=[tool_def]),
    )

    attrs = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)[0]['attributes']
    assert attrs['gen_ai.tool.definitions'] == snapshot(
        [
            {
                'type': 'function',
                'name': 'weather',
                'description': 'get the weather before\udce4after',
                'parameters': {'type': 'object', 'properties': {}},
            }
        ]
    )
    assert 'weather' in attrs['model_request_parameters']['function_tools'][0]['name']


async def test_instrumented_model_excludes_request_parameters(capfire: CaptureLogfire):
    """`include_model_request_parameters=False` omits the `model_request_parameters` span attribute.

    `gen_ai.tool.definitions` is emitted independently of this setting, so the tools available for a
    request are still recorded on the span.
    """
    tool_def = ToolDefinition(
        name='get_weather',
        description='Get the weather',
        parameters_json_schema={'type': 'object', 'properties': {'city': {'type': 'string'}}},
    )

    model = InstrumentedModel(MyModel(), InstrumentationSettings(include_model_request_parameters=False))
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Hello')], timestamp=IsDatetime())]
    await model.request(
        messages,
        model_settings=None,
        model_request_parameters=ModelRequestParameters(function_tools=[tool_def]),
    )

    attrs = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)[0]['attributes']
    assert 'model_request_parameters' not in attrs
    assert 'model_request_parameters' not in attrs['logfire.json_schema']['properties']
    assert attrs['gen_ai.tool.definitions'] == snapshot(
        [
            {
                'type': 'function',
                'name': 'get_weather',
                'description': 'Get the weather',
                'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}},
            }
        ]
    )


async def test_instrumented_model_request_error(capfire: CaptureLogfire):
    """Test _instrument() when the wrapped model raises before finish() is called."""

    class ErrorModel(MyModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            raise RuntimeError('model error')

    model = InstrumentedModel(ErrorModel())
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Hello')], timestamp=IsDatetime())]

    with pytest.raises(RuntimeError, match='model error'):
        await model.request(
            messages,
            model_settings=None,
            model_request_parameters=ModelRequestParameters(),
        )

    # Span should still be created, but without finish()-specific attributes
    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert len(spans) == 1
    assert spans[0]['attributes']['gen_ai.request.model'] == 'gpt-4o'
    # finish() was never called, so response-specific attributes are absent
    assert 'gen_ai.response.id' not in spans[0]['attributes']
    assert 'gen_ai.usage.input_tokens' not in spans[0]['attributes']


@pytest.mark.parametrize(
    'headers,include_content,expected',
    [
        ({'X-Request-Id': 'req-123'}, True, 'req-123'),
        ({'x-request-id': 'req-123'}, False, 'req-123'),
        ({'request-id': 'req_anthropic'}, False, 'req_anthropic'),
        ({'x-request-id': 'req-123', 'request-id': 'req_other'}, True, 'req-123'),
        ({'retry-after': '1'}, True, None),
        (None, True, None),
    ],
)
@pytest.mark.parametrize('stream', [False, True])
async def test_instrumented_model_http_error_records_provider_request_id(
    capfire: CaptureLogfire, headers: dict[str, str] | None, include_content: bool, expected: str | None, stream: bool
):
    """A failed request's span carries the provider's request ID, even with `include_content=False`."""

    class HTTPErrorModel(MyModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            raise ModelHTTPError(500, 'gpt-4o', body='boom', headers=headers)

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[Any] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            raise ModelHTTPError(500, 'gpt-4o', body='boom', headers=headers)
            yield  # pragma: no cover

    model = InstrumentedModel(HTTPErrorModel(), InstrumentationSettings(include_content=include_content))
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('Hello')], timestamp=IsDatetime())]

    with pytest.raises(ModelHTTPError):
        if stream:
            async with model.request_stream(messages, None, ModelRequestParameters()):
                pass  # pragma: no cover
        else:
            await model.request(messages, None, ModelRequestParameters())

    [span] = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert span['attributes'].get('pydantic_ai.provider.request_id') == expected
    assert 'gen_ai.response.id' not in span['attributes']


@pytest.mark.parametrize('stream', [False, True])
async def test_agent_http_error_records_provider_request_id(capfire: CaptureLogfire, stream: bool):
    """Through the agent's `Instrumentation` capability, the failed `chat` span carries the provider's request ID too."""

    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(500, 'gpt-4o', body='boom', headers={'x-request-id': 'req-123'})

    async def fail_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise ModelHTTPError(500, 'gpt-4o', body='boom', headers={'x-request-id': 'req-123'})
        yield  # pragma: no cover

    agent = Agent(
        FunctionModel(fail, stream_function=fail_stream),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )

    with pytest.raises(ModelHTTPError):
        if stream:
            async with agent.run_stream('Hello'):
                pass  # pragma: no cover
        else:
            await agent.run('Hello')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    [chat] = [span for span in spans if span['name'].startswith('chat ')]
    assert chat['attributes']['pydantic_ai.provider.request_id'] == 'req-123'


async def test_instrumented_model_non_http_error_has_no_provider_request_id(capfire: CaptureLogfire):
    class ErrorModel(MyModel):
        async def request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            raise ModelAPIError('gpt-4o', 'connection failed')

    model = InstrumentedModel(ErrorModel())
    with pytest.raises(ModelAPIError):
        await model.request([ModelRequest(parts=[UserPromptPart('Hello')])], None, ModelRequestParameters())

    [span] = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    assert 'pydantic_ai.provider.request_id' not in span['attributes']


async def test_wrapped_model_receives_unprepared_request():
    """The wrapped model must be handed the originals, not the span's prepared context.

    `prepare_request` is not idempotent: every model re-prepares whatever it is given, so forwarding
    an already-prepared context makes the second pass append the prompted-output instructions again
    and re-walk an already-transformed JSON schema. Regression test for the behaviour introduced in
    #5429 and released in v1.100.0.
    """
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.output import OutputObjectDefinition
    from pydantic_ai.profiles import ModelProfile

    seen: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(len(info.instructions or ''))
        return ModelResponse(parts=[TextPart('{"answer": "x"}')])

    wrapped = FunctionModel(respond, profile=ModelProfile(default_structured_output_mode='prompted'))
    params = ModelRequestParameters(
        output_mode='auto',
        output_object=OutputObjectDefinition(json_schema={'type': 'object', 'properties': {}}),
        allow_text_output=True,
    )
    messages: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart('hi')])]

    await wrapped.request(messages, None, params)
    baseline = seen[-1]

    await InstrumentedModel(wrapped, InstrumentationSettings(tracer_provider=NoOpTracerProvider())).request(
        messages, None, params
    )
    assert seen[-1] == baseline, 'instrumentation changed the instructions the wrapped model received'


@dataclass(kw_only=True)
class _ReminderPart(InstructionCapabilityPart, namespace='test_instrumented', name='reminder'):
    pass


def test_a_downgraded_instruction_part_takes_the_role_the_model_saw_it_in():
    """A trace mustn't show text with no authority as if the application had said it."""
    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                _ReminderPart(content='From the application.', source=OperatorSource()),
                _ReminderPart(content='From a judge.', source=ModelSource('trajectory judge')),
            ]
        )
    ]
    assert InstrumentationSettings(include_content=True, version=6).messages_to_otel_messages(messages) == snapshot(
        [
            {
                'role': 'system',
                'parts': [
                    {
                        'type': 'text',
                        'content': 'From the application.',
                        'pydantic_ai.part': {
                            'part_kind': 'capability',
                            'kind': 'test_instrumented.reminder',
                            'capability_id': None,
                            'source': {'source_kind': 'operator', 'authority': 'operator'},
                            'authority': 'operator',
                        },
                    }
                ],
            },
            {
                'role': 'user',
                'parts': [
                    {
                        'type': 'text',
                        'content': 'From a judge.',
                        'pydantic_ai.part': {
                            'part_kind': 'capability',
                            'kind': 'test_instrumented.reminder',
                            'capability_id': None,
                            'source': {'source_kind': 'model', 'authority': 'none', 'author': 'trajectory judge'},
                            'authority': 'none',
                        },
                    }
                ],
            },
        ]
    )


@dataclass(kw_only=True)
class _PagePart(DataCapabilityPart, namespace='test_instrumented', name='page', tag='page'):
    pass


@pytest.mark.parametrize(
    'include_content, expected',
    [
        pytest.param(
            False,
            snapshot(
                [
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.reminder',
                        'capability_id': 'reminders',
                        'source': {'source_kind': 'operator', 'authority': 'operator'},
                        'authority': 'operator',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.reminder',
                        'capability_id': 'judge',
                        'source': {'source_kind': 'model', 'authority': 'none'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': None,
                        'source': {
                            'source_kind': 'tool-result',
                            'authority': 'none',
                            'tool_name': 'fetch',
                            'tool_call_id': 'call_1',
                        },
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': None,
                        'source': {'source_kind': 'workspace', 'authority': 'user'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': None,
                        'source': {'source_kind': 'imported', 'authority': 'none', 'harness': 'claude-code'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': '[REDACTED]',
                        'source': {'source_kind': 'capability', 'authority': 'none', 'capability_id': '[REDACTED]'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': 'reminders',
                        'source': {'source_kind': 'capability', 'authority': 'none', 'capability_id': 'reminders'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': '[REDACTED]',
                        'source': {'source_kind': 'imported', 'authority': 'none', 'harness': 'claude-code'},
                        'authority': 'none',
                    },
                ]
            ),
            id='without-content',
        ),
        pytest.param(
            True,
            snapshot(
                [
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.reminder',
                        'capability_id': 'reminders',
                        'source': {'source_kind': 'operator', 'authority': 'operator'},
                        'authority': 'operator',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.reminder',
                        'capability_id': 'judge',
                        'source': {'source_kind': 'model', 'authority': 'none', 'author': 'trajectory judge'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': None,
                        'source': {
                            'source_kind': 'tool-result',
                            'authority': 'none',
                            'tool_name': 'fetch',
                            'tool_call_id': 'call_1',
                        },
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': None,
                        'source': {'source_kind': 'workspace', 'authority': 'user', 'path': 'notes.md'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': None,
                        'source': {'source_kind': 'imported', 'authority': 'none', 'harness': 'claude-code'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': '[REDACTED]',
                        'source': {'source_kind': 'capability', 'authority': 'none', 'capability_id': '[REDACTED]'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': 'reminders',
                        'source': {'source_kind': 'capability', 'authority': 'none', 'capability_id': 'reminders'},
                        'authority': 'none',
                    },
                    {
                        'part_kind': 'capability',
                        'kind': 'test_instrumented.page',
                        'capability_id': '<pager:1a2b3c>',
                        'source': {'source_kind': 'imported', 'authority': 'none', 'harness': 'claude-code'},
                        'authority': 'none',
                    },
                ]
            ),
            id='with-content',
        ),
    ],
)
async def test_a_capability_part_records_who_it_came_from(
    include_content: bool, expected: list[object], tmp_path: Path
):
    """Each part names its kind, capability, source and effective authority, with or without content.

    A workspace path and a model's author label can quote content, so they're recorded only with it, and the id of
    an MCP server derived from its URL is redacted. Not a VCR test: most of these sources come from capabilities and
    workspaces rather than a provider exchange, so the parts are built directly.
    """
    (tmp_path / 'notes.md').write_text('A file.')
    workspace_source = await WorkspaceSource.from_workspace(
        AuthorityWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)), authority='user'), 'notes.md'
    )
    parts: list[ModelRequestPart] = [
        _ReminderPart(content='From the application.', source=OperatorSource(), capability_id='reminders'),
        _ReminderPart(content='From a judge.', source=ModelSource('trajectory judge'), capability_id='judge'),
        _PagePart(content='A page.', source=ToolResultSource(tool_name='fetch', tool_call_id='call_1')),
        _PagePart(content='A file.', source=workspace_source),
        _PagePart(content='Imported.', source=ImportedSource('claude-code')),
        _PagePart(
            content='Via a server.',
            source=CapabilitySource('mcp:example.com', authority='none'),
            capability_id='mcp:example.com',
        ),
        _PagePart(
            content='Lowered.', source=CapabilitySource('reminders', authority='none'), capability_id='reminders'
        ),
        # From an unnamed capability in an earlier run, under the id that run assigned it.
        _PagePart(content='From before.', source=ImportedSource('claude-code'), capability_id='<pager:1a2b3c>'),
    ]
    messages: list[ModelMessage] = [ModelRequest(parts=parts)]
    otel_messages = InstrumentationSettings(include_content=include_content, version=6).messages_to_otel_messages(
        messages, mcp_url_ids=frozenset({'mcp:example.com'})
    )
    identities = [part.get('pydantic_ai.part') for message in otel_messages for part in message['parts']]
    assert identities == expected


def test_a_capability_part_records_the_capability_that_enqueued_it_on_the_run_span(capfire: CaptureLogfire):
    """The stored history on the run span carries each part's identity, recorded without content.

    A capability without an id of its own has one the run assigned from its class name, which is withheld without
    content. Not a VCR test: what's checked is the run span, which doesn't depend on the model's response.
    """

    @dataclass
    class Reminds(AbstractCapability[object]):
        async def before_model_request(
            self, ctx: RunContext[object], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.enqueue(_ReminderPart(content=OperatorText('Be brief.'), source=OperatorSource()))
            return request_context

    agent = Agent(
        TestModel(),
        capabilities=[
            Reminds(id='reminds'),
            Reminds(),
            Instrumentation(settings=InstrumentationSettings(include_content=False)),
        ],
    )
    agent.run_sync('Hello')
    [run_span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if 'pydantic_ai.all_messages' in span['attributes']
    ]
    identities = [
        part['pydantic_ai.part']
        for message in run_span['attributes']['pydantic_ai.all_messages']
        for part in message['parts']
        if 'pydantic_ai.part' in part
    ]
    assert identities == snapshot(
        [
            {
                'part_kind': 'capability',
                'kind': 'test_instrumented.reminder',
                'capability_id': 'reminds',
                'source': {'source_kind': 'operator', 'authority': 'operator'},
                'authority': 'operator',
            },
            {
                'part_kind': 'capability',
                'kind': 'test_instrumented.reminder',
                'capability_id': '[REDACTED]',
                'source': {'source_kind': 'operator', 'authority': 'operator'},
                'authority': 'operator',
            },
        ]
    )


def test_a_dynamic_capabilitys_class_name_is_withheld_from_a_part_it_enqueues_in_for_run(capfire: CaptureLogfire):
    """A capability a factory returns is registered under the wrapper that stands in for it, yet names a part it
    enqueues in `for_run` by its own class, which is withheld without content all the same.

    Not a VCR test: what's checked is the run span, which doesn't depend on the model's response.
    """

    @dataclass
    class RemindsOnStart(AbstractCapability[object]):
        async def for_run(self, ctx: RunContext[object]) -> AbstractCapability[object]:
            ctx.enqueue(_ReminderPart(content=OperatorText('Be brief.'), source=OperatorSource()))
            return self

    def reminds_on_start(ctx: RunContext[object]) -> AbstractCapability[object]:
        return RemindsOnStart()

    agent = Agent(
        TestModel(),
        capabilities=[reminds_on_start, Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )
    agent.run_sync('Hello')
    [run_span] = [
        span
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if 'pydantic_ai.all_messages' in span['attributes']
    ]
    identities = [
        part['pydantic_ai.part']
        for message in run_span['attributes']['pydantic_ai.all_messages']
        for part in message['parts']
        if 'pydantic_ai.part' in part
    ]
    assert identities == snapshot(
        [
            {
                'part_kind': 'capability',
                'kind': 'test_instrumented.reminder',
                'capability_id': '[REDACTED]',
                'source': {'source_kind': 'operator', 'authority': 'operator'},
                'authority': 'operator',
            }
        ]
    )


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('marked_in_history', [False, True])
def test_a_request_span_redacts_a_capability_parts_url_derived_mcp_id(
    cached: bool, marked_in_history: bool, capfire: CaptureLogfire
):
    """A capability part still in the history a request sends names the MCP server by its URL-derived id.

    The id is known to be URL-derived either from the request or from a native MCP call elsewhere in the history,
    and is redacted in the per-message JSON cache an agent run uses as well as without one. Not a VCR test: an agent
    run only fills the cache after the request knows its ids, so the stale fragment is seeded directly.
    """
    settings = InstrumentationSettings(include_content=False)
    part = _PagePart(content='Via a server.', source=CapabilitySource('mcp:example.com', authority='none'))
    messages: list[ModelMessage] = [ModelRequest(parts=[part])]
    if marked_in_history:
        parameters = ModelRequestParameters()
        messages.insert(0, ModelResponse(parts=[NativeToolCallPart('mcp_server:mcp:example.com', {})]))
    else:
        parameters = ModelRequestParameters(_telemetry_mcp_url_ids={'mcp:example.com'})
    cache: MessageJsonCache | None = None
    if cached:
        cache = {}
        # A fragment cached before the request knew the id is rebuilt rather than reused.
        settings._input_messages_json(messages[-1:], cache)  # pyright: ignore[reportPrivateUsage]
    with settings.tracer.start_as_current_span('chat') as span:
        settings.handle_messages(
            messages, ModelResponse(parts=[TextPart('ok')]), span, parameters, message_json_cache=cache
        )
    [chat] = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    message = chat['attributes']['gen_ai.input.messages'][-1]
    assert message['parts'][0]['pydantic_ai.part']['source'] == {
        'source_kind': 'capability',
        'authority': 'none',
        'capability_id': '[REDACTED]',
    }


def _reminder_agent(profile: ModelProfile, settings: InstrumentationSettings | None = None) -> Agent[None, str]:
    """An agent that adds a request-scoped reminder to each of its three requests: two tool calls, then an answer."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls = sum(isinstance(message, ModelResponse) for message in messages)
        if calls < 2:
            return ModelResponse(
                parts=[ToolCallPart('get_weather', {'city': ['Paris', 'Oslo'][calls]}, f'call_{calls}')]
            )
        return ModelResponse(parts=[TextPart('done')])

    class Reminder(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            ctx.enqueue(
                _ReminderPart(
                    content=OperatorText(f'Reminder {ctx.run_step}.'), source=OperatorSource(), scope='request'
                )
            )
            return request_context

    agent = Agent(
        FunctionModel(respond, profile=profile),
        capabilities=[Reminder(), Instrumentation(settings=settings or InstrumentationSettings())],
    )

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'{city}: 18C'

    return agent


def _chat_span_input_messages(capfire: CaptureLogfire) -> list[Any]:
    return [
        span['attributes']['gen_ai.input.messages']
        for span in capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
        if 'gen_ai.input.messages' in span['attributes']
    ]


async def test_later_request_spans_mark_answered_request_scoped_prompts(capfire: CaptureLogfire):
    """Where the API clears a request-scoped system prompt itself, every later request still sends it.

    The span of the request that sent it renders it normally; every later span marks it `visible: false`,
    since the model no longer sees it. The run's per-message JSON cache rebuilds the fragment once the
    request has been answered.
    """
    profile = ModelProfile(supports_inline_system_prompts=True, supports_request_scoped_system_prompts=True)

    await _reminder_agent(profile).run('Weather in Paris, then Oslo?')

    assert _chat_span_input_messages(capfire) == snapshot(
        [
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Weather in Paris, then Oslo?'}]},
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 1.'}]},
            ],
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Weather in Paris, then Oslo?'}]},
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 1.', 'visible': False}]},
                {
                    'role': 'assistant',
                    'parts': [
                        {'type': 'tool_call', 'id': 'call_0', 'name': 'get_weather', 'arguments': {'city': 'Paris'}}
                    ],
                },
                {
                    'role': 'user',
                    'parts': [
                        {'type': 'tool_call_response', 'id': 'call_0', 'name': 'get_weather', 'result': 'Paris: 18C'}
                    ],
                },
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 2.'}]},
            ],
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Weather in Paris, then Oslo?'}]},
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 1.', 'visible': False}]},
                {
                    'role': 'assistant',
                    'parts': [
                        {'type': 'tool_call', 'id': 'call_0', 'name': 'get_weather', 'arguments': {'city': 'Paris'}}
                    ],
                },
                {
                    'role': 'user',
                    'parts': [
                        {'type': 'tool_call_response', 'id': 'call_0', 'name': 'get_weather', 'result': 'Paris: 18C'}
                    ],
                },
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 2.', 'visible': False}]},
                {
                    'role': 'assistant',
                    'parts': [
                        {'type': 'tool_call', 'id': 'call_1', 'name': 'get_weather', 'arguments': {'city': 'Oslo'}}
                    ],
                },
                {
                    'role': 'user',
                    'parts': [
                        {'type': 'tool_call_response', 'id': 'call_1', 'name': 'get_weather', 'result': 'Oslo: 18C'}
                    ],
                },
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 3.'}]},
            ],
        ]
    )


async def test_answered_request_scoped_prompt_marker_without_content(capfire: CaptureLogfire):
    """The marker carries no content, so it's recorded with `include_content=False` too."""
    profile = ModelProfile(supports_inline_system_prompts=True, supports_request_scoped_system_prompts=True)

    await _reminder_agent(profile, InstrumentationSettings(include_content=False)).run('Weather in Paris, then Oslo?')

    assert _chat_span_input_messages(capfire)[-1] == snapshot(
        [
            {'role': 'user', 'parts': [{'type': 'text'}]},
            {'role': 'system', 'parts': [{'type': 'text', 'visible': False}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call', 'id': 'call_0', 'name': 'get_weather'}]},
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'call_0', 'name': 'get_weather'}]},
            {'role': 'system', 'parts': [{'type': 'text', 'visible': False}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call', 'id': 'call_1', 'name': 'get_weather'}]},
            {'role': 'user', 'parts': [{'type': 'tool_call_response', 'id': 'call_1', 'name': 'get_weather'}]},
            {'role': 'system', 'parts': [{'type': 'text'}]},
        ]
    )


@pytest.mark.moves_cache_prefix(reason=REQUEST_SCOPED_PROMPT_DROPPED)
async def test_answered_request_scoped_prompts_are_absent_from_later_spans(capfire: CaptureLogfire):
    """Where the API can't clear a request-scoped system prompt, `prepare_messages` leaves it out of later requests.

    The request spans record the prepared messages, so a later span doesn't list it at all.
    """
    await _reminder_agent(ModelProfile(supports_inline_system_prompts=True)).run('Weather in Paris, then Oslo?')

    assert _chat_span_input_messages(capfire)[-1] == snapshot(
        [
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'Weather in Paris, then Oslo?'}]},
            {
                'role': 'assistant',
                'parts': [{'type': 'tool_call', 'id': 'call_0', 'name': 'get_weather', 'arguments': {'city': 'Paris'}}],
            },
            {
                'role': 'user',
                'parts': [
                    {'type': 'tool_call_response', 'id': 'call_0', 'name': 'get_weather', 'result': 'Paris: 18C'}
                ],
            },
            {
                'role': 'assistant',
                'parts': [{'type': 'tool_call', 'id': 'call_1', 'name': 'get_weather', 'arguments': {'city': 'Oslo'}}],
            },
            {
                'role': 'user',
                'parts': [{'type': 'tool_call_response', 'id': 'call_1', 'name': 'get_weather', 'result': 'Oslo: 18C'}],
            },
            {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 3.'}]},
        ]
    )


async def test_instrumented_model_marks_answered_request_scoped_prompts(capfire: CaptureLogfire):
    """A request outside an agent run, serialized without the per-message cache, marks an answered prompt too."""
    model = InstrumentedModel(
        FunctionModel(
            lambda messages, info: ModelResponse(parts=[TextPart('done')]),
            profile=ModelProfile(supports_inline_system_prompts=True, supports_request_scoped_system_prompts=True),
        ),
        InstrumentationSettings(),
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Weather in Paris?'), SystemPromptPart('Reminder 1.', scope='request')]),
        ModelResponse(parts=[ToolCallPart('get_weather', {'city': 'Paris'}, 'call_1')]),
        ModelRequest(
            parts=[
                ToolReturnPart('get_weather', 'Paris: 18C', 'call_1'),
                SystemPromptPart('Reminder 2.', scope='request'),
            ]
        ),
    ]

    await model.request(messages, None, ModelRequestParameters())

    assert _chat_span_input_messages(capfire) == snapshot(
        [
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Weather in Paris?'}]},
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 1.', 'visible': False}]},
                {
                    'role': 'assistant',
                    'parts': [
                        {'type': 'tool_call', 'id': 'call_1', 'name': 'get_weather', 'arguments': {'city': 'Paris'}}
                    ],
                },
                {
                    'role': 'user',
                    'parts': [
                        {'type': 'tool_call_response', 'id': 'call_1', 'name': 'get_weather', 'result': 'Paris: 18C'}
                    ],
                },
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 2.'}]},
            ]
        ]
    )


class _UppercaseInstrumentationSettings(InstrumentationSettings):
    """Upper-cases recorded text, the way an override can redact or rewrite what a trace records."""

    def messages_to_otel_messages(
        self, messages: list[ModelMessage], *, mcp_url_ids: frozenset[str] = frozenset()
    ) -> list[_otel_messages.ChatMessage]:
        otel_messages = super().messages_to_otel_messages(messages, mcp_url_ids=mcp_url_ids)
        for otel_message in otel_messages:
            for part in otel_message['parts']:
                if part['type'] == 'text' and 'content' in part:
                    part['content'] = part['content'].upper()
        return otel_messages


async def test_messages_to_otel_messages_override_applies_to_marked_spans(capfire: CaptureLogfire):
    """An override of `messages_to_otel_messages` still shapes `gen_ai.input.messages`, and the marker is added to its result."""
    profile = ModelProfile(supports_inline_system_prompts=True, supports_request_scoped_system_prompts=True)

    await _reminder_agent(profile, _UppercaseInstrumentationSettings()).run('Weather in Paris, then Oslo?')

    assert [
        [part for message in messages if message['role'] == 'system' for part in message['parts']]
        for messages in _chat_span_input_messages(capfire)
    ] == snapshot(
        [
            [{'type': 'text', 'content': 'REMINDER 1.'}],
            [{'type': 'text', 'content': 'REMINDER 1.', 'visible': False}, {'type': 'text', 'content': 'REMINDER 2.'}],
            [
                {'type': 'text', 'content': 'REMINDER 1.', 'visible': False},
                {'type': 'text', 'content': 'REMINDER 2.', 'visible': False},
                {'type': 'text', 'content': 'REMINDER 3.'},
            ],
        ]
    )


async def test_answered_request_scoped_prompt_left_unmarked_when_an_override_reshapes_messages(
    capfire: CaptureLogfire,
):
    """Where an override returns a different shape than the default conversion, no part can be attributed to the prompt."""

    class DropUserMessages(InstrumentationSettings):
        def messages_to_otel_messages(
            self, messages: list[ModelMessage], *, mcp_url_ids: frozenset[str] = frozenset()
        ) -> list[_otel_messages.ChatMessage]:
            otel_messages = super().messages_to_otel_messages(messages, mcp_url_ids=mcp_url_ids)
            return [message for message in otel_messages if message['role'] != 'user']

    model = InstrumentedModel(
        FunctionModel(
            lambda messages, info: ModelResponse(parts=[TextPart('done')]),
            profile=ModelProfile(supports_inline_system_prompts=True, supports_request_scoped_system_prompts=True),
        ),
        DropUserMessages(),
    )
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Weather in Paris?'), SystemPromptPart('Reminder 1.', scope='request')]),
        ModelResponse(parts=[TextPart('Sunny.')]),
        ModelRequest(parts=[UserPromptPart('And Oslo?')]),
    ]

    await model.request(messages, None, ModelRequestParameters())

    assert _chat_span_input_messages(capfire) == snapshot(
        [
            [
                {'role': 'system', 'parts': [{'type': 'text', 'content': 'Reminder 1.'}]},
                {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Sunny.'}]},
            ]
        ]
    )


# --- Part rendering coverage -------------------------------------------------------------------------------------------
#
# Every message part type is classified for how instrumentation renders it into OTel GenAI messages.
#
# `InstrumentationSettings.messages_to_otel_messages` turns history into `gen_ai.input.messages`,
# `gen_ai.output.messages` and `pydantic_ai.all_messages`. A request's consecutive parts that share a role make up one
# message, so a part type that renders no OTel part but still takes a role becomes an empty message and splits the
# messages around it. Each member of `ModelRequestPart` and `ModelResponsePart` has an entry here, with a part built
# the way real code builds one, saying what it renders as at each instrumentation version, or why it renders as
# nothing.

_PartT = TypeVar('_PartT', covariant=True)

Role = Literal['system', 'user', 'assistant', 'tool']


@dataclass(frozen=True)
class Rendered(Generic[_PartT]):
    """A part type traces show: at least one OTel part, in a message with the role each version gives it."""

    build: Callable[[], _PartT]
    v5: Role
    v6: Role
    reason: str


@dataclass(frozen=True)
class Silent(Generic[_PartT]):
    """A part type traces leave out on purpose: a message renders exactly as it would without the part.

    A response renders as one assistant message even with no parts, the envelope
    `test_chat_span_closed_for_contentless_response` in `tests/realtime/test_instrumentation.py` pins, so a silent
    response part leaves that envelope rather than no message.
    """

    build: Callable[[], _PartT]
    reason: str


@dataclass(kw_only=True)
class RequestsLeftPart(InstructionCapabilityPart, namespace='test_instrumented'):
    """An instruction a capability enqueues mid-run, in the application's voice."""


_TOOL_RESPONSE_ROLE = (
    'A `tool_call_response`, which version 6 moves to the `tool` role the semantic conventions pair it with.'
)

_REQUEST_PARTS: dict[type, Rendered[ModelRequestPart] | Silent[ModelRequestPart]] = {
    SystemPromptPart: Rendered(
        lambda: SystemPromptPart('You are a weather assistant.'),
        v5='system',
        v6='system',
        reason="The application's prompt, in the system voice.",
    ),
    UserPromptPart: Rendered(
        lambda: UserPromptPart('What is the weather in Paris?'),
        v5='user',
        v6='user',
        reason="The user's turn.",
    ),
    SpeechPart: Rendered(
        lambda: SpeechPart(speaker='user', transcript='What is the weather in Paris?'),
        v5='user',
        v6='user',
        reason="A realtime user turn: its transcript renders as text and its retained audio as a blob, in the user's turn.",
    ),
    ToolSearchReturnPart: Rendered(
        lambda: ToolSearchReturnPart(content={'discovered_tools': [{'name': 'get_forecast'}]}, tool_call_id='call_1'),
        v5='user',
        v6='tool',
        reason=_TOOL_RESPONSE_ROLE,
    ),
    LoadCapabilityReturnPart: Rendered(
        lambda: LoadCapabilityReturnPart(content={'message': "Capability 'refunds' loaded."}, tool_call_id='call_1'),
        v5='user',
        v6='tool',
        reason=_TOOL_RESPONSE_ROLE,
    ),
    ToolReturnPart: Rendered(
        lambda: ToolReturnPart(tool_name='get_weather', content='Sunny, 22 degrees.', tool_call_id='call_1'),
        v5='user',
        v6='tool',
        reason=_TOOL_RESPONSE_ROLE,
    ),
    RetryPromptPart: Rendered(  # pyright: ignore[reportDeprecated]
        lambda: legacy_retry_prompt_part(content='City not found.', tool_name='get_weather', tool_call_id='call_1'),
        v5='user',
        v6='tool',
        reason=(
            'The legacy retry, still in the stored history `pydantic_ai.all_messages` records. One naming a tool is a '
            '`tool_call_response`, which version 6 moves to the `tool` role.'
        ),
    ),
    RetryFeedbackPart: Rendered(
        lambda: RetryFeedbackPart(content='Please return text or call a tool.', retry=RetryInfo('no_output')),
        v5='user',
        v6='system',
        reason=(
            "Built with the fixed `'no_output'` text the agent loop writes, which version 6 moves to the system voice "
            'it reaches the model in. Feedback that can quote the model stays `user` at every version.'
        ),
    ),
    ToolAvailabilityDeltaPart: Rendered(
        lambda: ToolAvailabilityDeltaPart(tools_added=['get_forecast']),
        v5='system',
        v6='system',
        reason='No role means "the set of tools changed", and `system` is the least misleading one.',
    ),
    CapabilityLoadDeltaPart: Rendered(
        lambda: CapabilityLoadDeltaPart(loaded=['refunds']),
        v5='system',
        v6='system',
        reason='No role means "the loaded capabilities changed", and `system` is the least misleading one.',
    ),
    ModelSettingsDeltaPart: Rendered(
        lambda: ModelSettingsDeltaPart(settings={'thinking': 'high'}),
        v5='system',
        v6='system',
        reason="A configuration change rather than anyone's words, so a `system` message.",
    ),
    InstructionDeltaPart: Rendered(
        lambda: InstructionDeltaPart(
            id=InstructionId(source=CapabilityInstructionSource(id='refunds')),
            content='Issue refunds only for orders under $100.',
        ),
        v5='system',
        v6='system',
        reason="A change to the operator's instructions, in the system voice.",
    ),
    InstructionBaselinePart: Silent(
        lambda: InstructionBaselinePart(instructions=[InstructionPart('You are a weather assistant.')]),
        reason=(
            'Records the instructions a request was sent with, which the request span reports as '
            '`gen_ai.system_instructions`. Rendered as a message it was an empty `system` one: '
            'https://github.com/pydantic/pydantic-ai/pull/10911.'
        ),
    ),
    CompactionPart: Rendered(
        lambda: CompactionPart(content='The user asked for the weather in Paris, which was sunny.'),
        v5='user',
        v6='user',
        reason=(
            "A summary the application or a capability wrote, such as Pydantic AI Harness's `SummarizingCompaction`, "
            'which models receive in the user voice.'
        ),
    ),
    CapabilityPart: Rendered(
        lambda: RequestsLeftPart(content='Two model requests left.', source=OperatorSource()),
        v5='system',
        v6='system',
        reason=(
            "Its role follows its effective authority: an instruction part with `'operator'` authority is a `system` "
            'message, a downgraded instruction or a data part a `user` one.'
        ),
    ),
}
"""How traces render each `ModelRequestPart` member, and a part to check it with."""

_RESPONSE_PARTS: dict[type, Rendered[ModelResponsePart] | Silent[ModelResponsePart]] = {
    TextPart: Rendered(
        lambda: TextPart('It is sunny in Paris.'),
        v5='assistant',
        v6='assistant',
        reason='A text part.',
    ),
    ToolSearchCallPart: Rendered(
        lambda: ToolSearchCallPart(args={'queries': ['weather forecast']}, tool_call_id='call_1'),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call` part.',
    ),
    LoadCapabilityCallPart: Rendered(
        lambda: LoadCapabilityCallPart(args={'id': 'refunds'}, tool_call_id='call_1'),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call` part.',
    ),
    ToolCallPart: Rendered(
        lambda: ToolCallPart('get_weather', {'city': 'Paris'}, tool_call_id='call_1'),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call` part.',
    ),
    NativeToolSearchCallPart: Rendered(
        lambda: NativeToolSearchCallPart(
            args={'queries': ['weather forecast']}, tool_call_id='srvtoolu_1', provider_name='anthropic'
        ),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call` part marked `builtin`.',
    ),
    NativeToolCallPart: Rendered(
        lambda: NativeToolCallPart(
            'web_search', {'query': 'weather in Paris'}, tool_call_id='ws_1', provider_name='openai'
        ),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call` part marked `builtin`.',
    ),
    NativeToolSearchReturnPart: Rendered(
        lambda: NativeToolSearchReturnPart(
            content={'discovered_tools': [{'name': 'get_forecast'}]},
            tool_call_id='srvtoolu_1',
            provider_name='anthropic',
        ),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call_response` part marked `builtin`, in the response that ran the tool.',
    ),
    NativeToolReturnPart: Rendered(
        lambda: NativeToolReturnPart(
            'web_search', {'status': 'completed'}, tool_call_id='ws_1', provider_name='openai'
        ),
        v5='assistant',
        v6='assistant',
        reason='A `tool_call_response` part marked `builtin`, in the response that ran the tool.',
    ),
    ThinkingPart: Rendered(
        lambda: ThinkingPart('The user wants the current weather.'),
        v5='assistant',
        v6='assistant',
        reason='A `thinking` part.',
    ),
    CompactionPart: Silent(
        # Built with content, as Anthropic's are: a part without content would render nothing even if the response
        # stopped skipping compaction parts.
        lambda: CompactionPart(
            content='The user asked for the weather in Paris, which was sunny.', provider_name='anthropic'
        ),
        reason="A provider's compaction item, replayed only to that provider: no OTel GenAI part type represents it.",
    ),
    FilePart: Rendered(
        lambda: FilePart(content=BinaryContent(data=b'\x89PNG\r\n\x1a\n', media_type='image/png')),
        v5='assistant',
        v6='assistant',
        reason='A generated file, as a `blob` part.',
    ),
    SpeechPart: Rendered(
        lambda: SpeechPart(speaker='assistant', transcript='It is sunny in Paris.'),
        v5='assistant',
        v6='assistant',
        reason='A realtime reply: its transcript renders as text and its retained audio as a blob.',
    ),
}
"""How traces render each `ModelResponsePart` member, and a part to check it with."""


def test_every_part_type_has_an_instrumentation_entry() -> None:
    """A new member of either part union fails here until its entry says how traces render it.

    Unit test because it walks the part unions, which no recorded run covers.
    """
    assert_classified(union_members(ModelRequestPart), _REQUEST_PARTS, complete_walk=True, table_name='_REQUEST_PARTS')
    assert_classified(
        union_members(ModelResponsePart), _RESPONSE_PARTS, complete_walk=True, table_name='_RESPONSE_PARTS'
    )


def _assert_renders_as_classified(
    part_type: type,
    entry: Rendered[_PartT] | Silent[_PartT],
    members: set[type],
    wrap: Callable[[list[_PartT]], ModelMessage],
    neighbour: _PartT,
    version: Literal[5, 6],
) -> None:
    part = entry.build()
    # Several members subclass another, so a part checks its entry only if no member below `part_type` claims it.
    assert {member for member in members if isinstance(part, member) and issubclass(member, part_type)} == {
        part_type
    }, f'The `{part_type.__name__}` entry builds a `{type(part).__name__}`.'
    render = InstrumentationSettings(version=version).messages_to_otel_messages
    if isinstance(entry, Silent):
        assert render([wrap([neighbour, part, neighbour])]) == render([wrap([neighbour, neighbour])]), (
            f'`{part_type.__name__}` is classified silent, but changes the messages around it.'
        )
        assert render([wrap([part])]) == render([wrap([])]), (
            f'`{part_type.__name__}` is classified silent, but renders a message of its own.'
        )
    else:
        role = entry.v5 if version == 5 else entry.v6
        assert [(message['role'], bool(message['parts'])) for message in render([wrap([part])])] == [(role, True)], (
            f'`{part_type.__name__}` should render one `{role}` message with at least one part.'
        )


@pytest.mark.parametrize('version', [5, 6])
@pytest.mark.parametrize('part_type', list(_REQUEST_PARTS), ids=[t.__name__ for t in _REQUEST_PARTS])
def test_request_part_renders_as_classified(part_type: type, version: Literal[5, 6]) -> None:
    """A request part renders in its classified role, or leaves the user's turn around it whole.

    Unit test because no recorded run produces every part type, and a cassette holds the request, not the trace.
    """
    _assert_renders_as_classified(
        part_type,
        _REQUEST_PARTS[part_type],
        union_members(ModelRequestPart),
        lambda parts: ModelRequest(parts=parts),
        UserPromptPart('What is the weather in Paris?'),
        version,
    )


@pytest.mark.parametrize('version', [5, 6])
@pytest.mark.parametrize('part_type', list(_RESPONSE_PARTS), ids=[t.__name__ for t in _RESPONSE_PARTS])
def test_response_part_renders_as_classified(part_type: type, version: Literal[5, 6]) -> None:
    """A response part renders at least one OTel part, or leaves the response's other parts as they were.

    Unit test because no recorded run produces every part type, and a cassette holds the response, not the trace.
    """
    _assert_renders_as_classified(
        part_type,
        _RESPONSE_PARTS[part_type],
        union_members(ModelResponsePart),
        lambda parts: ModelResponse(parts=parts),
        TextPart('It is sunny in Paris.'),
        version,
    )


async def test_instrumented_model_excludes_message_history(capfire: CaptureLogfire):
    """`include_message_history=False` records only the current request's messages on a model request span.

    Unit test because a cassette holds the request a provider served, not the span it ends.
    """
    model = InstrumentedModel(MyModel(), InstrumentationSettings(include_message_history=False))
    messages: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Earlier')], timestamp=IsDatetime()),
        ModelResponse(parts=[TextPart('Earlier answer')]),
        ModelRequest(parts=[UserPromptPart('Hello')], timestamp=IsDatetime()),
    ]
    await model.request(messages, model_settings=None, model_request_parameters=ModelRequestParameters())

    attrs = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)[0]['attributes']
    assert attrs['gen_ai.input.messages'] == snapshot(
        [{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}]
    )
