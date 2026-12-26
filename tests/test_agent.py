import asyncio
import inspect
import json
import re
import sys
import threading
from collections import defaultdict
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Callable, Iterator, Sequence
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import FrameType, SimpleNamespace
from typing import TYPE_CHECKING, Annotated, Any, Final, Generic, Literal, NewType, Optional, Self, TypeVar, Union

import anyio
import pytest
from dirty_equals import IsJson
from jsonschema.validators import validator_for
from pydantic import AliasChoices, AliasPath, BaseModel, Field, TypeAdapter, ValidationError, field_validator
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import ErrorDetails, to_json
from typing_extensions import TypeAliasType, TypedDict

from pydantic_ai import (
    AbstractToolset,
    Agent,
    AgentRetries,
    AgentRun,
    AgentRunResultEvent,
    AgentSpec,
    AudioUrl,
    BinaryContent,
    BinaryImage,
    CallDeferred,
    CombinedToolset,
    DocumentUrl,
    EndStrategy,
    ExternalToolset,
    FilePart,
    FunctionToolset,
    ImageUrl,
    IncompleteToolCall,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelProfile,
    ModelRequest,
    ModelRequestContext,
    ModelResponse,
    ModelResponsePart,
    ModelRetry,
    ModelSelectionContext,
    NativeToolCallPart,
    NativeToolReturnPart,
    OutputRetriesExceeded,
    OutputTokenLimitExceeded,
    PrefixedToolset,
    RequestUsage,
    RetryFeedbackPart,
    RetryInfo,
    RunContext,
    SpeechPart,
    SystemPromptPart,
    TemplateStr,
    TextPart,
    ThinkingPart,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolRetriesExceeded,
    ToolReturn,
    ToolReturnPart,
    UnexpectedModelBehavior,
    UsageLimits,
    UserError,
    UserPromptPart,
    VideoUrl,
    capture_run_messages,
)
from pydantic_ai._agent_graph import ModelRequestNode, _check_continuation_usage  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._json_schema_validation import _unique_key  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._output import (
    NativeOutput,
    NativeOutputSchema,
    OutputSpec,
    PromptedOutput,
    TextOutput,
)
from pydantic_ai.agent import AbstractAgent, AgentRunResult, EventStreamHandler, WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    Hooks,
    NativeTool,
    PrepareOutputTools,
    PrepareTools,
    RaiseContentFilterError,
    SelectModel,
    WrapRunHandler,
)
from pydantic_ai.durable_exec._base import construction_toolsets
from pydantic_ai.exceptions import ContentFilterError, ToolRetryError
from pydantic_ai.messages import AgentStreamEvent, FunctionToolResultEvent, ModelResponseStreamEvent
from pydantic_ai.models import KnownModelName, Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, BuiltinToolCallsReturns, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.native_tools import (
    CodeExecutionTool,
    MCPServerTool,
    WebSearchTool,
    WebSearchUserLocation,
)
from pydantic_ai.output import OutputContext, OutputObjectDefinition, StructuredDict, ToolOutput
from pydantic_ai.providers import Provider
from pydantic_ai.realtime import RealtimeModelSettings
from pydantic_ai.result import RunUsage, StreamedRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolDefinition, ToolDenied
from pydantic_ai.workspaces import WorkspaceUnavailableError
from pydantic_graph import End
from tests._timeouts import READINESS_WAIT_TIMEOUT
from tests.canonical_system_utils import StampedModel
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

if TYPE_CHECKING:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.alibaba import AlibabaProvider
    from pydantic_ai.providers.anthropic import AnthropicProvider
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.cerebras import CerebrasProvider
    from pydantic_ai.providers.cohere import CohereProvider
    from pydantic_ai.providers.crusoe import CrusoeProvider
    from pydantic_ai.providers.deepseek import DeepSeekProvider
    from pydantic_ai.providers.fireworks import FireworksProvider
    from pydantic_ai.providers.github import GitHubProvider  # pyright: ignore[reportDeprecated]
    from pydantic_ai.providers.google import GoogleProvider
    from pydantic_ai.providers.groq import GroqProvider
    from pydantic_ai.providers.heroku import HerokuProvider
    from pydantic_ai.providers.litellm import LiteLLMProvider
    from pydantic_ai.providers.meta import MetaProvider
    from pydantic_ai.providers.mistral import MistralProvider
    from pydantic_ai.providers.moonshotai import MoonshotAIProvider
    from pydantic_ai.providers.nebius import NebiusProvider
    from pydantic_ai.providers.ollama import OllamaProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    from pydantic_ai.providers.otari import OtariProvider
    from pydantic_ai.providers.ovhcloud import OVHcloudProvider
    from pydantic_ai.providers.sambanova import SambaNovaProvider
    from pydantic_ai.providers.stav import StavProvider
    from pydantic_ai.providers.together import TogetherProvider
    from pydantic_ai.providers.vercel import VercelProvider
    from pydantic_ai.providers.vllm import VLLMProvider
else:
    try:
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.alibaba import AlibabaProvider
        from pydantic_ai.providers.azure import AzureProvider
        from pydantic_ai.providers.cerebras import CerebrasProvider
        from pydantic_ai.providers.crusoe import CrusoeProvider
        from pydantic_ai.providers.deepseek import DeepSeekProvider
        from pydantic_ai.providers.fireworks import FireworksProvider
        from pydantic_ai.providers.github import GitHubProvider  # pyright: ignore[reportDeprecated]
        from pydantic_ai.providers.heroku import HerokuProvider
        from pydantic_ai.providers.meta import MetaProvider
        from pydantic_ai.providers.moonshotai import MoonshotAIProvider
        from pydantic_ai.providers.nebius import NebiusProvider
        from pydantic_ai.providers.ollama import OllamaProvider
        from pydantic_ai.providers.openai import OpenAIProvider
        from pydantic_ai.providers.openrouter import OpenRouterProvider
        from pydantic_ai.providers.otari import OtariProvider
        from pydantic_ai.providers.ovhcloud import OVHcloudProvider
        from pydantic_ai.providers.sambanova import SambaNovaProvider
        from pydantic_ai.providers.stav import StavProvider
        from pydantic_ai.providers.together import TogetherProvider
        from pydantic_ai.providers.vercel import VercelProvider
        from pydantic_ai.providers.vllm import VLLMProvider
    except ImportError:  # pragma: lax no cover
        AlibabaProvider = AzureProvider = CerebrasProvider = DeepSeekProvider = None
        CrusoeProvider = FireworksProvider = GitHubProvider = HerokuProvider = None
        MetaProvider = MoonshotAIProvider = NebiusProvider = OllamaProvider = OpenAIProvider = None
        OpenAIChatModel = None
        OpenRouterProvider = OtariProvider = OVHcloudProvider = SambaNovaProvider = StavProvider = None
        TogetherProvider = VercelProvider = VLLMProvider = None

    try:
        from pydantic_ai.providers.anthropic import AnthropicProvider
    except ImportError:  # pragma: lax no cover
        AnthropicProvider = None

    try:
        from pydantic_ai.providers.cohere import CohereProvider
    except ImportError:  # pragma: lax no cover
        CohereProvider = None

    try:
        from pydantic_ai.providers.google import GoogleProvider
    except ImportError:  # pragma: lax no cover
        GoogleProvider = None

    try:
        from pydantic_ai.providers.groq import GroqProvider
    except ImportError:  # pragma: lax no cover
        GroqProvider = None

    try:
        from pydantic_ai.providers.litellm import LiteLLMProvider
    except ImportError:  # pragma: lax no cover
        LiteLLMProvider = None

    try:
        from pydantic_ai.providers.mistral import MistralProvider
    except ImportError:  # pragma: lax no cover
        MistralProvider = None

from ._inline_snapshot import snapshot
from .conftest import (
    IsDatetime,
    IsInstance,
    IsNow,
    IsStr,
    TestEnv,
    assert_cancellation_leaks_no_tasks,
    iter_message_parts,
    legacy_retry_prompt_part,
    message,
    message_part,
    no_leaked_tasks,
)
from .continuation_utils import ScriptedContinuationModel, scripted_response
from .model_lifecycle_utils import CheckpointingLifecycleModel, LifecycleTrackingModel

requires_openai = pytest.mark.skipif(OpenAIProvider is None, reason='openai not installed')  # pyright: ignore[reportUnnecessaryComparison]
requires_anthropic = pytest.mark.skipif(AnthropicProvider is None, reason='anthropic not installed')  # pyright: ignore[reportUnnecessaryComparison]
requires_cohere = pytest.mark.skipif(CohereProvider is None, reason='cohere not installed')  # pyright: ignore[reportUnnecessaryComparison]
requires_google = pytest.mark.skipif(GoogleProvider is None, reason='google-genai not installed')  # pyright: ignore[reportUnnecessaryComparison]
requires_groq = pytest.mark.skipif(GroqProvider is None, reason='groq not installed')  # pyright: ignore[reportUnnecessaryComparison]
requires_litellm = pytest.mark.skipif(LiteLLMProvider is None, reason='litellm not installed')  # pyright: ignore[reportUnnecessaryComparison]
requires_mistral = pytest.mark.skipif(MistralProvider is None, reason='mistral not installed')  # pyright: ignore[reportUnnecessaryComparison]


def test_run_sync_replaces_closed_event_loop(closed_event_loop: asyncio.AbstractEventLoop):
    """`run_sync` must replace a closed thread-current event loop.

    This uses `TestModel` rather than VCR because the failure occurs while scheduling the
    coroutine, before any model request is made.
    """
    agent = Agent(TestModel(custom_output_text='success'))
    result = agent.run_sync('Hello')
    replacement_loop = asyncio.get_event_loop()

    assert result.output == 'success'
    assert replacement_loop is not closed_event_loop
    assert not replacement_loop.is_closed()

    agent.run_sync('Hello again')
    assert asyncio.get_event_loop() is replacement_loop
    assert not asyncio.all_tasks(replacement_loop)


def test_run_sync_creates_missing_event_loop(missing_event_loop: asyncio.AbstractEventLoop):
    """`run_sync` must create and install an event loop when the thread has none.

    This uses `TestModel` rather than VCR because the behavior occurs before any
    model request is made.
    """
    result = Agent(TestModel(custom_output_text='success')).run_sync('Hello')
    replacement_loop = asyncio.get_event_loop()

    assert result.output == 'success'
    assert replacement_loop is not missing_event_loop
    assert not replacement_loop.is_closed()
    assert not asyncio.all_tasks(replacement_loop)


def test_result_tuple():
    def return_tuple(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"response": ["foo", "bar"]}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_tuple), output_type=tuple[str, str])

    result = agent.run_sync('Hello')
    assert isinstance(result.run_id, str)
    assert result.output == ('foo', 'bar')
    assert result.response == snapshot(
        ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name='final_result',
                    args='{"response": ["foo", "bar"]}',
                    tool_call_id=IsStr(),
                    tool_kind='output',
                )
            ],
            usage=RequestUsage(input_tokens=51, output_tokens=7),
            model_name='function:return_tuple:',
            model_id='function:function:return_tuple:',
            timestamp=IsDatetime(),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


class Person(BaseModel):
    name: str


# Generic classes for testing tool name sanitization with generic types
T = TypeVar('T')


class ResultGeneric(BaseModel, Generic[T]):
    """A generic result class."""

    value: T
    success: bool


class StringData(BaseModel):
    text: str


def test_result_list_of_models_with_stringified_response():
    def return_list(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        # Simulate providers that return the nested payload as a JSON string under "response"
        args_json = json.dumps(
            {
                'response': json.dumps(
                    [
                        {'name': 'John Doe'},
                        {'name': 'Jane Smith'},
                    ]
                )
            }
        )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_list), output_type=list[Person])

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        [
            Person(name='John Doe'),
            Person(name='Jane Smith'),
        ]
    )


class Foo(BaseModel):
    a: int
    b: str


def test_result_pydantic_model():
    def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"a": 1, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_model), output_type=Foo)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)
    assert result.output.model_dump() == {'a': 1, 'b': 'foo'}


def test_result_pydantic_model_retry():
    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args_json = '{"a": "wrong", "b": "foo"}'
        else:
            args_json = '{"a": 42, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_model), output_type=Foo)

    assert agent.name is None

    result = agent.run_sync('Hello')
    assert agent.name == 'agent'
    assert isinstance(result.output, Foo)
    assert result.output.model_dump() == {'a': 42, 'b': 'foo'}
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"a": "wrong", "b": "foo"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=7),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content=[
                            {
                                'type': 'int_parsing',
                                'loc': ['a'],
                                'msg': 'Input should be a valid integer, unable to parse string as an integer',
                                'input': 'wrong',
                            }
                        ],
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"a": 42, "b": "foo"}', tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=77, output_tokens=14),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.all_messages_json().startswith(b'[{"parts":[{"content":"Hello",')


def test_result_pydantic_model_validation_error():
    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args_json = '{"a": 1, "b": "foo"}'
        else:
            args_json = '{"a": 1, "b": "bar"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    class Bar(BaseModel):
        a: int
        b: str

        @field_validator('b')
        def check_b(cls, v: str) -> str:
            if v == 'foo':
                raise ValueError('must not be foo')
            return v

    agent = Agent(FunctionModel(return_model), output_type=Bar)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Bar)
    assert result.output.model_dump() == snapshot({'a': 1, 'b': 'bar'})
    messages_part_kinds = [(m.kind, [p.part_kind for p in m.parts]) for m in result.all_messages()]
    assert messages_part_kinds == snapshot(
        [
            ('request', ['user-prompt']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
        ]
    )

    retry = message_part(result.all_messages(), ToolReturnPart, message_index=2)
    assert retry.outcome == 'retried'
    assert retry.content == snapshot(
        [{'type': 'value_error', 'loc': ['b'], 'msg': 'Value error, must not be foo', 'input': 'foo'}]
    )


def test_output_validator():
    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args_json = '{"a": 41, "b": "foo"}'
        else:
            args_json = '{"a": 42, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_model), output_type=Foo)

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Foo) -> Foo:
        assert ctx.tool_name == 'final_result'
        if o.a == 42:
            return o
        else:
            raise ModelRetry('"a" should be 42')

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)
    assert result.output.model_dump() == {'a': 42, 'b': 'foo'}
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"a": 41, "b": "foo"}', tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=7),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='"a" should be 42',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"a": 42, "b": "foo"}', tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=59, output_tokens=14),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.parametrize('end_strategy', ['graceful', 'exhaustive'])
def test_output_validator_retries(end_strategy: EndStrategy):
    """Test that ctx.retry and ctx.max_retries are correctly tracked in RunContext for output validators."""
    retries_log: list[int] = []
    max_retries_log: list[int] = []
    target_retries = 3

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        # Always return the same value, let the validator control retries
        args_json = '{"a": 1, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(
        FunctionModel(return_model), output_type=Foo, retries={'output': target_retries}, end_strategy=end_strategy
    )

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Foo) -> Foo:
        retries_log.append(ctx.retry)
        max_retries_log.append(ctx.max_retries)
        # Succeed on the last retry
        if ctx.retry == target_retries:
            return o
        else:
            raise ModelRetry(f'Retry {ctx.retry}')

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)

    # Should have been called target_retries + 1 times (0, 1, 2, 3)
    assert retries_log == [0, 1, 2, 3]
    assert max_retries_log == [target_retries] * (target_retries + 1)


def test_output_function_retries():
    """Test that ctx.retry and ctx.max_retries are correctly tracked in RunContext for output functions."""
    retries_log: list[int] = []
    max_retries_log: list[int] = []
    target_retries = 3

    def get_weather(ctx: RunContext, text: str) -> str:
        retries_log.append(ctx.retry)
        max_retries_log.append(ctx.max_retries)
        if ctx.retry == target_retries:
            return f'Weather: {text}'
        else:
            raise ModelRetry(f'Retry {ctx.retry}')

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='sunny')])

    agent = Agent(FunctionModel(return_model), output_type=TextOutput(get_weather), retries={'output': target_retries})

    result = agent.run_sync('Hello')
    assert result.output == 'Weather: sunny'

    # Should have been called target_retries + 1 times (0, 1, 2, 3)
    assert retries_log == [0, 1, 2, 3]
    assert max_retries_log == [target_retries] * (target_retries + 1)


def test_tool_output_function_retries():
    """Test that ctx.retry and ctx.max_retries are correctly tracked in RunContext for tool output functions."""
    retries_log: list[int] = []
    max_retries_log: list[int] = []
    target_retries = 3

    def get_weather(ctx: RunContext, city: str) -> str:
        retries_log.append(ctx.retry)
        max_retries_log.append(ctx.max_retries)
        if ctx.retry == target_retries:
            return f'Weather in {city}'
        else:
            raise ModelRetry(f'Retry {ctx.retry}')

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_model), output_type=get_weather, retries={'output': target_retries})

    result = agent.run_sync('Hello')
    assert result.output == 'Weather in Mexico City'

    # Should have been called target_retries + 1 times (0, 1, 2, 3)
    assert retries_log == [0, 1, 2, 3]
    assert max_retries_log == [target_retries] * (target_retries + 1)


def test_tool_output_max_retries_overrides_agent_retries():
    """ToolOutput.max_retries takes priority over Agent retries. Regression test for #4678."""
    retries_log: list[int] = []
    max_retries_log: list[int] = []
    target_retries = 5

    def get_weather(ctx: RunContext, city: str) -> str:
        retries_log.append(ctx.retry)
        max_retries_log.append(ctx.max_retries)
        if ctx.retry < target_retries:
            raise ModelRetry(f'Retry {ctx.retry}')
        return f'Weather in {city}'

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    # Agent retries=2 (lower than ToolOutput), ToolOutput max_retries=5
    # The ToolOutput value should take priority, allowing 5 retries
    agent = Agent(
        FunctionModel(return_model),
        output_type=ToolOutput(get_weather, max_retries=target_retries),
        retries={'tools': 2, 'output': 2},
    )

    result = agent.run_sync('Hello')
    assert result.output == 'Weather in Mexico City'
    assert retries_log == [0, 1, 2, 3, 4, 5]
    assert max_retries_log == [target_retries] * (target_retries + 1)
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=6),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry 0',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=5),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=12),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry 1',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=2, max_retries=5),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=61, output_tokens=18),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry 2',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=3, max_retries=5),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=66, output_tokens=24),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry 3',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=4, max_retries=5),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=71, output_tokens=30),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry 4',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=5, max_retries=5),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=76, output_tokens=36),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_tool_output_max_retries_per_tool():
    """Multiple ToolOutputs with different max_retries are tracked independently. Regression test for #4678."""
    a_max_retries_seen: list[int] = []
    b_max_retries_seen: list[int] = []

    def output_a(ctx: RunContext, value: str) -> str:
        a_max_retries_seen.append(ctx.max_retries)
        if ctx.retry < 3:
            raise ModelRetry(f'Retry A {ctx.retry}')
        return f'A: {value}'

    def output_b(ctx: RunContext, value: str) -> str:
        b_max_retries_seen.append(ctx.max_retries)
        raise ModelRetry(f'Retry B {ctx.retry}')

    tool_names: dict[str, str] = {}
    call_count = 0

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        assert info.output_tools is not None
        tool_names.update({t.name: t.name for t in info.output_tools})

        name_a = next(n for n in tool_names if 'output_a' in n)
        name_b = next(n for n in tool_names if 'output_b' in n)

        # First call output_b to verify it sees max_retries=1, then switch to output_a
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(name_b, '{"value": "x"}')])
        return ModelResponse(parts=[ToolCallPart(name_a, '{"value": "hello"}')])

    # output_a gets 3 retries, output_b gets 1 — agent default is 0
    agent = Agent(
        FunctionModel(return_model),
        output_type=[
            ToolOutput(output_a, max_retries=3),
            ToolOutput(output_b, max_retries=1),
        ],
        retries={'tools': 0, 'output': 0},
    )

    result = agent.run_sync('Hello')
    assert result.output == 'A: hello'
    # output_b was called once and saw its own max_retries=1
    assert b_max_retries_seen == [1]
    # output_a was called 4 times (retries 0-3) and saw its own max_retries=3
    assert a_max_retries_seen == [3, 3, 3, 3]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result_output_b',
                        args='{"value": "x"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry B 0',
                        tool_name='final_result_output_b',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result_output_a',
                        args='{"value": "hello"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=57, output_tokens=10),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry A 0',
                        tool_name='final_result_output_a',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=3),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result_output_a',
                        args='{"value": "hello"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=63, output_tokens=15),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry A 1',
                        tool_name='final_result_output_a',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=2, max_retries=3),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result_output_a',
                        args='{"value": "hello"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=69, output_tokens=20),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Retry A 2',
                        tool_name='final_result_output_a',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=3, max_retries=3),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result_output_a',
                        args='{"value": "hello"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=75, output_tokens=25),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result_output_a',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_tool_retry_budget_survives_interleaved_tool_calls():
    """A tool's retry budget accumulates across steps even when other tool calls are interleaved between its failures.

    Regression test for #6581: retry counts were rebuilt each step from only the tools that failed that
    step, so a repeatedly failing tool that wasn't called in an intervening step had its count reset to 0
    and looped forever instead of hitting `max_retries`.
    """
    flaky_retries: list[int] = []

    def call_flaky_then_other(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        return ModelResponse(parts=[ToolCallPart('flaky_tool' if step % 2 == 0 else 'other_tool', {})])

    agent = Agent(FunctionModel(call_flaky_then_other), retries=2)

    @agent.tool
    def flaky_tool(ctx: RunContext[object]) -> str:
        flaky_retries.append(ctx.retry)
        raise ModelRetry('always fails')

    @agent.tool_plain
    def other_tool() -> str:
        return 'ok'

    with pytest.raises(UnexpectedModelBehavior, match="Tool 'flaky_tool' exceeded max retries count of 2"):
        agent.run_sync('go')

    assert flaky_retries == [0, 1, 2]


def test_tool_retry_count_resets_after_successful_call():
    """A tool's retry count resets to 0 after it succeeds, then re-accumulates on the next failure."""
    retries_seen: list[int] = []

    def keep_calling(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        if step < 4:
            return ModelResponse(parts=[ToolCallPart('sometimes_tool', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(keep_calling), retries=2)

    @agent.tool
    def sometimes_tool(ctx: RunContext[object]) -> str:
        retries_seen.append(ctx.retry)
        if len(retries_seen) % 2 == 1:
            raise ModelRetry('fails on odd calls')
        return 'ok'

    result = agent.run_sync('go')
    assert result.output == 'done'
    assert retries_seen == [0, 1, 0, 1]


class TestPartialOutput:
    """Tests for `ctx.partial_output` flag in output validators and output functions."""

    # NOTE: When changing tests in this class:
    # 1. Follow the existing order
    # 2. Update tests in `tests/test_streaming.py::TestPartialOutput` as well

    def test_output_validator_text(self):
        """Test that output validators receive correct value for `partial_output` with text output."""
        call_log: list[tuple[str, bool]] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Hello world!')])

        agent = Agent(FunctionModel(return_model))

        @agent.output_validator
        def validate_output(ctx: RunContext, output: str) -> str:
            call_log.append((output, ctx.partial_output))
            return output

        result = agent.run_sync('test')

        assert result.output == 'Hello world!'
        assert call_log == snapshot([('Hello world!', False)])

    def test_output_validator_structured(self):
        """Test that output validators receive correct value for `partial_output` with structured output."""
        call_log: list[tuple[Foo, bool]] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            tool_name = info.output_tools[0].name
            args_json = '{"a": 42, "b": "foo"}'
            return ModelResponse(parts=[ToolCallPart(tool_name, args_json)])

        agent = Agent(FunctionModel(return_model), output_type=Foo)

        @agent.output_validator
        def validate_output(ctx: RunContext, output: Foo) -> Foo:
            call_log.append((output, ctx.partial_output))
            return output

        result = agent.run_sync('test')

        assert result.output == Foo(a=42, b='foo')
        assert call_log == snapshot([(Foo(a=42, b='foo'), False)])

    def test_output_function_text(self):
        """Test that output functions receive correct value for `partial_output` with text output."""
        call_log: list[tuple[str, bool]] = []

        def process_output(ctx: RunContext, text: str) -> str:
            call_log.append((text, ctx.partial_output))
            return text.upper()

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[TextPart('Hello world!')])

        agent = Agent(FunctionModel(return_model), output_type=TextOutput(process_output))
        result = agent.run_sync('test')

        assert result.output == 'HELLO WORLD!'
        assert call_log == snapshot([('Hello world!', False)])

    def test_output_function_structured(self):
        """Test that output functions receive correct value for `partial_output` with structured output."""
        call_log: list[tuple[Foo, bool]] = []

        def process_foo(ctx: RunContext, foo: Foo) -> Foo:
            call_log.append((foo, ctx.partial_output))
            return Foo(a=foo.a * 2, b=foo.b.upper())

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            tool_name = info.output_tools[0].name
            args_json = '{"a": 21, "b": "foo"}'
            return ModelResponse(parts=[ToolCallPart(tool_name, args_json)])

        agent = Agent(FunctionModel(return_model), output_type=process_foo)
        result = agent.run_sync('test')

        assert result.output == Foo(a=42, b='FOO')
        assert call_log == snapshot([(Foo(a=21, b='foo'), False)])

    def test_output_function_structured_get_output(self):
        """Test that output functions receive correct value for `partial_output` with sync run."""
        call_log: list[tuple[Foo, bool]] = []

        def process_foo(ctx: RunContext, foo: Foo) -> Foo:
            call_log.append((foo, ctx.partial_output))
            return Foo(a=foo.a * 2, b=foo.b.upper())

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            tool_name = info.output_tools[0].name
            args_json = '{"a": 21, "b": "foo"}'
            return ModelResponse(parts=[ToolCallPart(tool_name, args_json)])

        agent = Agent(FunctionModel(return_model), output_type=ToolOutput(process_foo, name='my_output'))
        result = agent.run_sync('test')

        assert result.output == Foo(a=42, b='FOO')
        assert call_log == snapshot([(Foo(a=21, b='foo'), False)])

    def test_output_function_structured_stream_output_only(self):
        """Test that output functions receive correct value for `partial_output` with sync run."""
        call_log: list[tuple[Foo, bool]] = []

        def process_foo(ctx: RunContext, foo: Foo) -> Foo:
            call_log.append((foo, ctx.partial_output))
            return Foo(a=foo.a * 2, b=foo.b.upper())

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            tool_name = info.output_tools[0].name
            args_json = '{"a": 21, "b": "foo"}'
            return ModelResponse(parts=[ToolCallPart(tool_name, args_json)])

        agent = Agent(FunctionModel(return_model), output_type=ToolOutput(process_foo, name='my_output'))
        result = agent.run_sync('test')

        assert result.output == Foo(a=42, b='FOO')
        assert call_log == snapshot([(Foo(a=21, b='foo'), False)])

    # NOTE: When changing tests in this class:
    # 1. Follow the existing order
    # 2. Update tests in `tests/test_streaming.py::TestPartialOutput` as well


def test_plain_response_then_tuple():
    call_index = 0

    def return_tuple(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_index

        assert info.output_tools is not None
        call_index += 1
        if call_index == 1:
            return ModelResponse(parts=[TextPart('hello')])
        else:
            args_json = '{"response": ["foo", "bar"]}'
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_tuple), output_type=ToolOutput(tuple[str, str]))

    result = agent.run_sync('Hello')
    assert result.output == ('foo', 'bar')
    assert call_index == 2
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:return_tuple:',
                model_id='function:function:return_tuple:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please include your response in a tool call.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"response": ["foo", "bar"]}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=60, output_tokens=8),
                model_name='function:return_tuple:',
                model_id='function:function:return_tuple:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result._output_tool_name == 'final_result'  # pyright: ignore[reportPrivateUsage]
    assert result.all_messages(output_tool_return_content='foobar')[-1] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='final_result',
                    content='foobar',
                    tool_call_id=IsStr(),
                    tool_kind='output',
                    timestamp=IsNow(tz=UTC),
                )
            ],
            timestamp=IsNow(tz=UTC),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )
    assert result.all_messages()[-1] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='final_result',
                    content='Final result processed.',
                    tool_call_id=IsStr(),
                    tool_kind='output',
                    timestamp=IsNow(tz=UTC),
                )
            ],
            timestamp=IsNow(tz=UTC),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_output_tool_return_content_str_return():
    agent = Agent('test')

    result = agent.run_sync('Hello')
    assert result.output == 'success (no tool calls)'
    assert result.response == snapshot(
        ModelResponse(
            parts=[TextPart(content='success (no tool calls)')],
            usage=RequestUsage(input_tokens=51, output_tokens=4),
            model_name='test',
            model_id='test:test',
            timestamp=IsDatetime(),
            provider_name='test',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )

    msg = re.escape('Cannot set output tool return content when the return type is `str`.')
    with pytest.raises(ValueError, match=msg):
        result.all_messages(output_tool_return_content='foobar')


def test_output_tool_return_content_no_tool():
    agent = Agent('test', output_type=int)

    result = agent.run_sync('Hello')
    assert result.output == 0
    result._output_tool_name = 'wrong'  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(LookupError, match=re.escape("No tool call found with tool name 'wrong'.")):
        result.all_messages(output_tool_return_content='foobar')


def test_response_tuple():
    m = TestModel()

    agent = Agent(m, output_type=tuple[str, str])

    result = agent.run_sync('Hello')
    assert result.output == snapshot(('a', 'a'))

    assert m.last_model_request_parameters is not None
    assert m.last_model_request_parameters.output_mode == 'tool'
    assert m.last_model_request_parameters.function_tools == snapshot([])
    assert m.last_model_request_parameters.allow_text_output is False

    assert m.last_model_request_parameters.output_tools is not None
    assert len(m.last_model_request_parameters.output_tools) == 1
    assert m.last_model_request_parameters.output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'properties': {
                        'response': {
                            'maxItems': 2,
                            'minItems': 2,
                            'prefixItems': [{'type': 'string'}, {'type': 'string'}],
                            'type': 'array',
                        }
                    },
                    'required': ['response'],
                    'type': 'object',
                },
                outer_typed_dict_key='response',
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def upcase(text: str) -> str:
    return text.upper()


@pytest.mark.parametrize(
    'input_union_callable',
    [
        lambda: Union[str, Foo],  # noqa: UP007
        lambda: Union[Foo, str],  # noqa: UP007
        lambda: str | Foo,
        lambda: Foo | str,
        lambda: [Foo, str],
        lambda: [TextOutput(upcase), ToolOutput(Foo)],
    ],
    ids=[
        'Union[str, Foo]',
        'Union[Foo, str]',
        'str | Foo',
        'Foo | str',
        '[Foo, str]',
        '[TextOutput(upcase), ToolOutput(Foo)]',
    ],
)
def test_response_union_allow_str(input_union_callable: Callable[[], Any]):
    try:
        union = input_union_callable()
    except TypeError:  # pragma: lax no cover
        pytest.skip('Python version does not support `|` syntax for unions')

    m = TestModel()
    agent: Agent[object, str | Foo] = Agent(m, output_type=union)

    got_tool_call_name = 'unset'

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Any) -> Any:
        nonlocal got_tool_call_name
        got_tool_call_name = ctx.tool_name
        return o

    assert agent._output_schema.allows_text  # pyright: ignore[reportPrivateUsage]

    result = agent.run_sync('Hello')
    assert isinstance(result.output, str)
    assert result.output.lower() == snapshot('success (no tool calls)')
    assert got_tool_call_name == snapshot(None)

    assert m.last_model_request_parameters is not None
    assert m.last_model_request_parameters.function_tools == snapshot([])
    assert m.last_model_request_parameters.allow_text_output is True

    assert m.last_model_request_parameters.output_tools is not None
    assert len(m.last_model_request_parameters.output_tools) == 1

    assert m.last_model_request_parameters.output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'properties': {
                        'a': {'type': 'integer'},
                        'b': {'type': 'string'},
                    },
                    'required': ['a', 'b'],
                    'title': 'Foo',
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
@pytest.mark.parametrize(
    'union_code',
    [
        pytest.param('OutputType = Union[Foo, Bar]'),
        pytest.param('OutputType = [Foo, Bar]'),
        pytest.param('OutputType = [ToolOutput(Foo), ToolOutput(Bar)]'),
        pytest.param('OutputType = Foo | Bar'),
        pytest.param('OutputType: TypeAlias = Foo | Bar'),
        pytest.param(
            'type OutputType = Foo | Bar', marks=pytest.mark.skipif(sys.version_info < (3, 12), reason='3.12+')
        ),
    ],
)
def test_response_multiple_return_tools(create_module: Callable[[str], Any], union_code: str):
    module_code = f'''
from pydantic import BaseModel
from typing import Union
from typing_extensions import TypeAlias
from pydantic_ai import ToolOutput

class Foo(BaseModel):
    a: int
    b: str


class Bar(BaseModel):
    """This is a bar model."""

    b: str

{union_code}
    '''

    mod = create_module(module_code)

    m = TestModel()
    agent = Agent(m, output_type=mod.OutputType)
    got_tool_call_name = 'unset'

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Any) -> Any:
        nonlocal got_tool_call_name
        got_tool_call_name = ctx.tool_name
        return o

    result = agent.run_sync('Hello')
    assert result.output == mod.Foo(a=0, b='a')
    assert got_tool_call_name == snapshot('final_result_Foo')

    assert m.last_model_request_parameters is not None
    assert m.last_model_request_parameters.function_tools == snapshot([])
    assert m.last_model_request_parameters.allow_text_output is False

    assert m.last_model_request_parameters.output_tools is not None
    assert len(m.last_model_request_parameters.output_tools) == 2

    assert m.last_model_request_parameters.output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result_Foo',
                description='Foo: The final response which ends this conversation',
                parameters_json_schema={
                    'properties': {
                        'a': {'type': 'integer'},
                        'b': {'type': 'string'},
                    },
                    'required': ['a', 'b'],
                    'title': 'Foo',
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
            ToolDefinition(
                name='final_result_Bar',
                description='This is a bar model.',
                parameters_json_schema={
                    'properties': {'b': {'type': 'string'}},
                    'required': ['b'],
                    'title': 'Bar',
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
        ]
    )

    result = agent.run_sync('Hello', model=TestModel(seed=1))
    assert result.output == mod.Bar(b='b')
    assert got_tool_call_name == snapshot('final_result_Bar')


def test_output_type_generic_class_name_sanitization():
    """Test that generic class names with brackets are properly sanitized."""
    # This will have a name like "ResultGeneric[StringData]" which needs sanitization
    output_type = [ResultGeneric[StringData], ResultGeneric[int]]

    m = TestModel()
    agent = Agent(m, output_type=output_type)
    agent.run_sync('Hello')

    # The sanitizer should remove brackets from the generic type name
    assert m.last_model_request_parameters is not None
    assert m.last_model_request_parameters.output_tools is not None
    assert len(m.last_model_request_parameters.output_tools) == 2

    tool_names = [tool.name for tool in m.last_model_request_parameters.output_tools]
    assert tool_names == snapshot(['final_result_ResultGenericStringData', 'final_result_ResultGenericint'])


def test_output_type_with_two_descriptions():
    class MyOutput(BaseModel):
        """Description from docstring"""

        valid: bool

    m = TestModel()
    agent = Agent(m, output_type=ToolOutput(MyOutput, description='Description from ToolOutput'))
    result = agent.run_sync('Hello')
    assert result.output == snapshot(MyOutput(valid=False))
    assert m.last_model_request_parameters is not None
    assert m.last_model_request_parameters.output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='Description from ToolOutput. Description from docstring',
                parameters_json_schema={
                    'properties': {'valid': {'type': 'boolean'}},
                    'required': ['valid'],
                    'title': 'MyOutput',
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_tool_output_union():
    class Foo(BaseModel):
        a: int
        b: str

    class Bar(BaseModel):
        c: bool

    m = TestModel()
    marker = ToolOutput(Foo | Bar, strict=False)
    agent = Agent(m, output_type=marker)
    result = agent.run_sync('Hello')
    assert result.output == snapshot(Foo(a=0, b='a'))
    assert m.last_model_request_parameters is not None
    assert m.last_model_request_parameters.output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    '$defs': {
                        'Bar': {
                            'properties': {'c': {'type': 'boolean'}},
                            'required': ['c'],
                            'title': 'Bar',
                            'type': 'object',
                        },
                        'Foo': {
                            'properties': {'a': {'type': 'integer'}, 'b': {'type': 'string'}},
                            'required': ['a', 'b'],
                            'title': 'Foo',
                            'type': 'object',
                        },
                    },
                    'properties': {'response': {'anyOf': [{'$ref': '#/$defs/Foo'}, {'$ref': '#/$defs/Bar'}]}},
                    'required': ['response'],
                    'type': 'object',
                },
                outer_typed_dict_key='response',
                strict=False,
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_function():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        return Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=get_weather)
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_function_with_run_context():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(ctx: RunContext, city: str) -> Weather:
        assert ctx is not None
        return Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=get_weather)
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_bound_instance_method():
    class Weather(BaseModel):
        temperature: float
        description: str

        def get_weather(self, city: str) -> Self:
            return self

    weather = Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=weather.get_weather)
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_bound_instance_method_with_run_context():
    class Weather(BaseModel):
        temperature: float
        description: str

        def get_weather(self, ctx: RunContext, city: str) -> Self:
            assert ctx is not None
            return self

    weather = Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=weather.get_weather)
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_function_with_retry():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        if city != 'Mexico City':
            raise ModelRetry('City not found, I only know Mexico City')
        return Weather(temperature=28.7, description='sunny')

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        if len(messages) == 1:
            args_json = '{"city": "New York City"}'
        else:
            args_json = '{"city": "Mexico City"}'

        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=get_weather)
    result = agent.run_sync('New York City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='New York City',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "New York City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=53, output_tokens=7),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='City not found, I only know Mexico City',
                        tool_name='final_result',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=64, output_tokens=13),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_output_type_text_output_function_with_retry():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(ctx: RunContext, city: str) -> Weather:
        assert ctx is not None
        if city != 'Mexico City':
            raise ModelRetry('City not found, I only know Mexico City')
        return Weather(temperature=28.7, description='sunny')

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        if len(messages) == 1:
            city = 'New York City'
        else:
            city = 'Mexico City'

        return ModelResponse(parts=[TextPart(content=city)])

    agent = Agent(FunctionModel(call_tool), output_type=TextOutput(get_weather))
    result = agent.run_sync('New York City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='New York City',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='New York City')],
                usage=RequestUsage(input_tokens=53, output_tokens=3),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='City not found, I only know Mexico City',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Mexico City')],
                usage=RequestUsage(input_tokens=82, output_tokens=5),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.parametrize(
    'output_type',
    [[str, str], [str, TextOutput(upcase)], [TextOutput(upcase), TextOutput(upcase)]],
)
def test_output_type_multiple_text_output(output_type: OutputSpec[str]):
    with pytest.raises(UserError, match=re.escape('Only one `str` or `TextOutput` is allowed.')):
        Agent('test', output_type=output_type)


def test_output_type_text_output_invalid():
    def int_func(x: int) -> str:
        return str(int)  # pragma: no cover

    with pytest.raises(UserError, match='TextOutput must take a function taking a single `str` argument'):
        output_type: TextOutput[str] = TextOutput(int_func)  # pyright: ignore[reportArgumentType]
        Agent('test', output_type=output_type)


class TextModel(BaseModel):
    text: str


class TextTypedDict(TypedDict):
    text: str


@dataclass
class TextDataclass:
    text: str


def model_arg(m: TextModel) -> str:
    return m.text  # pragma: no cover


def model_arg_named_like_field(text: TextModel) -> str:
    return text.text  # pragma: no cover


def typed_dict_arg(m: TextTypedDict) -> str:
    return m['text']  # pragma: no cover


def typed_dict_arg_named_like_field(text: TextTypedDict) -> str:
    return text['text']  # pragma: no cover


def dataclass_arg_named_like_field(text: TextDataclass) -> str:
    return text.text  # pragma: no cover


def ctx_and_model_arg_named_like_field(ctx: RunContext[None], text: TextModel) -> str:
    return text.text  # pragma: no cover


@pytest.mark.parametrize(
    'output_function',
    [
        model_arg,
        model_arg_named_like_field,
        typed_dict_arg,
        typed_dict_arg_named_like_field,
        dataclass_arg_named_like_field,
        ctx_and_model_arg_named_like_field,
    ],
)
def test_output_type_text_output_model_like_arg(output_function: Callable[..., str]):
    """A model-like arg takes the model's JSON schema, so a model with one `str` field looks like a `str` arg.

    The function would still be handed the raw text, so it's rejected like any other non-`str` arg.

    Not a VCR test: the `UserError` is raised when the agent is created, before any request is sent.
    """
    with pytest.raises(UserError, match='TextOutput must take a function taking a single `str` argument'):
        Agent('test', output_type=TextOutput(output_function))


TextAlias = str


def str_arg(text: str) -> str:
    return f'text={text}'


def type_alias_str_arg(text: TextAlias) -> str:
    return f'text={text}'


def constrained_str_arg(text: Annotated[str, Field(max_length=10)]) -> str:
    return f'text={text}'


def ctx_and_str_arg(ctx: RunContext[None], text: str) -> str:
    return f'text={text}'


@pytest.mark.parametrize('output_function', [str_arg, type_alias_str_arg, constrained_str_arg, ctx_and_str_arg])
def test_output_type_text_output_str_arg_forms(output_function: Callable[..., str]):
    """Every form of `str` arg passes the construction check that rejects a model-like arg.

    Not a VCR test: the check runs when the agent is created, and calling the function with the text is in-memory
    framework behavior that no provider response changes.
    """

    def respond(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='hello')])

    agent = Agent(FunctionModel(respond), output_type=TextOutput(output_function))
    assert agent.run_sync('hi').output == 'text=hello'


def test_output_type_native_output_must_be_only():
    """Test that NativeOutput must be the only output type."""
    with pytest.raises(UserError, match=re.escape('`NativeOutput` must be the only output type.')):
        Agent('test', output_type=[NativeOutput(str), str])


def test_output_type_native_output_with_deferred_tool_requests():
    """Test that NativeOutput cannot contain DeferredToolRequests."""
    with pytest.raises(UserError, match='`NativeOutput` cannot contain `DeferredToolRequests`'):
        Agent('test', output_type=NativeOutput([DeferredToolRequests]))


def test_output_type_native_output_with_binary_image():
    """Test that NativeOutput cannot contain BinaryImage."""
    with pytest.raises(UserError, match='`NativeOutput` cannot contain `BinaryImage`'):
        Agent('test', output_type=NativeOutput([BinaryImage]))


def test_output_type_prompted_output_must_be_only():
    """Test that PromptedOutput must be the only output type."""
    with pytest.raises(UserError, match=re.escape('`PromptedOutput` must be the only output type.')):
        Agent('test', output_type=[PromptedOutput(str), str])


def test_output_type_prompted_output_with_deferred_tool_requests():
    """Test that PromptedOutput cannot contain DeferredToolRequests."""
    with pytest.raises(UserError, match='`PromptedOutput` cannot contain `DeferredToolRequests`'):
        Agent('test', output_type=PromptedOutput([DeferredToolRequests]))


def test_output_type_prompted_output_with_binary_image():
    """Test that PromptedOutput cannot contain BinaryImage."""
    with pytest.raises(UserError, match='`PromptedOutput` cannot contain `BinaryImage`'):
        Agent('test', output_type=PromptedOutput([BinaryImage]))


def test_output_type_async_function():
    class Weather(BaseModel):
        temperature: float
        description: str

    async def get_weather(city: str) -> Weather:
        return Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=get_weather)
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_function_with_custom_tool_name():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        return Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=ToolOutput(get_weather, name='get_weather'))
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='get_weather',
                description='The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )


def test_output_type_function_or_model():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        return Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=[get_weather, Weather])
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result_get_weather',
                description='get_weather: The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
            ToolDefinition(
                name='final_result_Weather',
                description='Weather: The final response which ends this conversation',
                parameters_json_schema={
                    'properties': {'temperature': {'type': 'number'}, 'description': {'type': 'string'}},
                    'required': ['temperature', 'description'],
                    'title': 'Weather',
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
        ]
    )


def test_output_type_text_output_function():
    def say_world(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='world')])

    agent = Agent(FunctionModel(say_world), output_type=TextOutput(upcase))
    result = agent.run_sync('hello')
    assert result.output == snapshot('WORLD')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                usage=RequestUsage(input_tokens=51, output_tokens=1),
                model_name='function:say_world:',
                model_id='function:function:say_world:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def text_alias(text: Annotated[str, Field(alias='theText')]) -> str:
    return f'text={text}'


def text_with_hidden_arg(text: str, b: SkipJsonSchema[int] = 1) -> str:
    return f'text={text}'


def text_with_var_kwargs(text: str, **kwargs: int) -> str:
    return f'text={text}'


def text_with_hidden_arg_aliased_as_text(text: str, b: SkipJsonSchema[Annotated[int, Field(alias='text')]] = 1) -> str:
    return f'text={text}'


def text_alias_with_hidden_arg(text: Annotated[str, Field(alias='theText')], b: SkipJsonSchema[int] = 1) -> str:
    return f'text={text}'


def text_alias_choices_with_hidden_arg(
    text: Annotated[str, Field(validation_alias=AliasChoices('theText', 't'))], b: SkipJsonSchema[int] = 1
) -> str:
    return f'text={text}'


def text_alias_with_var_kwargs(text: Annotated[str, Field(alias='theText')] = 'default', **kwargs: int) -> str:
    return f'text={text}'


def text_alias_positional_only_with_hidden_arg(
    text: Annotated[str, Field(alias='theText')], /, b: SkipJsonSchema[int] = 1
) -> str:
    return f'text={text}'


def text_alias_path_with_hidden_arg(
    text: Annotated[str, Field(validation_alias=AliasPath('payload', 'text'))], b: SkipJsonSchema[int] = 1
) -> str:
    return f'text={text}'


class TextOutputNode(BaseModel):
    value: int
    children: list['TextOutputNode'] = []


class TextOutputLeaf(BaseModel):
    value: int


def text_alias_with_hidden_model_args(
    text: Annotated[str, Field(alias='theText')],
    node: SkipJsonSchema[Annotated[TextOutputNode | None, Field(alias='n')]] = None,
    leaf: SkipJsonSchema[Annotated[TextOutputLeaf | None, Field(alias='l')]] = None,
) -> str:
    return f'text={text}'


def text_alias_shared_with_hidden_arg(
    text: Annotated[str, Field(alias='theText')], b: SkipJsonSchema[Annotated[int, Field(alias='theText')]] = 1
) -> str:
    return f'text={text}'


def text_alias_shared_with_hidden_arg_and_var_kwargs(
    text: Annotated[str, Field(alias='theText')] = 'default',
    b: SkipJsonSchema[Annotated[int, Field(alias='theText')]] = 1,
    **kwargs: int,
) -> str:
    return f'text={text}'


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize(
    'output_function',
    [
        text_alias,
        text_with_hidden_arg,
        text_with_var_kwargs,
        text_with_hidden_arg_aliased_as_text,
        text_alias_with_hidden_arg,
        text_alias_choices_with_hidden_arg,
        text_alias_with_var_kwargs,
        text_alias_positional_only_with_hidden_arg,
        text_alias_path_with_hidden_arg,
        text_alias_with_hidden_model_args,
        text_alias_shared_with_hidden_arg,
        text_alias_shared_with_hidden_arg_and_var_kwargs,
    ],
)
async def test_output_type_text_output_function_str_arg(output_function: Callable[..., str], stream: bool):
    """`TextOutput` calls the function with the text under the str arg's Python name, not its alias.

    Not a VCR test: mapping a parameter alias back to its Python name is in-memory framework behavior.
    """

    def respond(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='hello')])

    async def stream_respond(_: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'hello'

    agent = Agent(FunctionModel(respond, stream_function=stream_respond), output_type=TextOutput(output_function))
    if stream:
        async with agent.run_stream('hi') as result:
            assert await result.get_output() == 'text=hello'
    else:
        assert (await agent.run('hi')).output == 'text=hello'


def text_alias_named_like_hidden_arg(
    text: Annotated[str, Field(alias='b')] = 'default', b: SkipJsonSchema[str] = 'hidden'
) -> str:
    return f'text={text} b={b}'


def text_alias_named_like_hidden_arg_without_default(
    text: Annotated[str, Field(alias='b')], b: SkipJsonSchema[str] = 'hidden'
) -> str:
    return f'text={text} b={b}'  # pragma: no cover


def text_alias_named_like_hidden_arg_positional_only(
    text: Annotated[str, Field(alias='b')] = 'default', /, b: SkipJsonSchema[str] = 'hidden'
) -> str:
    return f'text={text} b={b}'  # pragma: no cover


def test_output_type_text_output_function_alias_named_like_hidden_arg():
    """`TextOutput` sends the text to a hidden arg named like the str arg's alias, deliberately.

    The JSON schema property `b` is the str arg's alias and also the hidden arg's Python name, and a property named
    after a parameter's Python name names only that parameter, though tool and `ToolOutput` validation give both args
    the value. Pydantic accepts the clash, and remapping or rejecting it would change runs that succeed, see
    https://github.com/pydantic/pydantic-ai/issues/13438. So the str arg keeps its default, and the call fails when it
    has none or is positional-only.
    Not a VCR test: mapping a parameter alias back to its Python name is in-memory framework behavior.
    """

    def respond(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='hello')])

    agent = Agent(FunctionModel(respond), output_type=TextOutput(text_alias_named_like_hidden_arg))
    assert agent.run_sync('hi').output == 'text=default b=hello'

    agent = Agent(FunctionModel(respond), output_type=TextOutput(text_alias_named_like_hidden_arg_without_default))
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'text'"):
        agent.run_sync('hi')

    agent = Agent(FunctionModel(respond), output_type=TextOutput(text_alias_named_like_hidden_arg_positional_only))
    with pytest.raises(KeyError, match="'text'"):
        agent.run_sync('hi')


def test_output_type_handoff_to_agent():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        return Weather(temperature=28.7, description='sunny')

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=get_weather)

    handoff_result = None

    async def handoff(city: str) -> Weather:
        result = await agent.run(f'Get me the weather in {city}')
        nonlocal handoff_result
        handoff_result = result
        return result.output

    def call_handoff_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    supervisor_agent = Agent(FunctionModel(call_handoff_tool), output_type=handoff)

    result = supervisor_agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Mexico City',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=52, output_tokens=6),
                model_name='function:call_handoff_tool:',
                model_id='function:function:call_handoff_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert handoff_result is not None
    assert handoff_result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Get me the weather in Mexico City',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args='{"city": "Mexico City"}',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=57, output_tokens=6),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_output_type_multiple_custom_tools():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        return Weather(temperature=28.7, description='sunny')

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(
        FunctionModel(call_tool),
        output_type=[
            ToolOutput(get_weather, name='get_weather'),
            ToolOutput(Weather, name='return_weather'),
        ],
    )
    result = agent.run_sync('Mexico City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='get_weather',
                description='get_weather: The final response which ends this conversation',
                parameters_json_schema={
                    'additionalProperties': False,
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
            ToolDefinition(
                name='return_weather',
                description='Weather: The final response which ends this conversation',
                parameters_json_schema={
                    'properties': {'temperature': {'type': 'number'}, 'description': {'type': 'string'}},
                    'required': ['temperature', 'description'],
                    'title': 'Weather',
                    'type': 'object',
                },
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
        ]
    )


def test_output_type_structured_dict():
    PersonDict = StructuredDict(
        {
            'type': 'object',
            'properties': {
                'name': {'type': 'string'},
                'age': {'type': 'integer'},
            },
            'required': ['name', 'age'],
        },
        name='Person',
        description='A person',
    )
    AnimalDict = StructuredDict(
        {
            'type': 'object',
            'properties': {
                'name': {'type': 'string'},
                'species': {'type': 'string'},
            },
            'required': ['name', 'species'],
        },
        name='Animal',
        description='An animal',
    )

    output_tools = None

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        nonlocal output_tools
        output_tools = info.output_tools

        args_json = '{"name": "John Doe", "age": 30}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(
        FunctionModel(call_tool),
        output_type=[PersonDict, AnimalDict],
    )

    result = agent.run_sync('Generate a person')

    assert result.output == snapshot({'name': 'John Doe', 'age': 30})
    assert output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result_Person',
                parameters_json_schema={
                    'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
                    'required': ['name', 'age'],
                    'title': 'Person',
                    'type': 'object',
                },
                description='A person',
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
            ToolDefinition(
                name='final_result_Animal',
                parameters_json_schema={
                    'properties': {'name': {'type': 'string'}, 'species': {'type': 'string'}},
                    'required': ['name', 'species'],
                    'title': 'Animal',
                    'type': 'object',
                },
                description='An animal',
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            ),
        ]
    )


class Apple(BaseModel):
    color: str


class Banana(BaseModel):
    length: float


def test_output_type_union_text_fallback():
    """A list `output_type` in tool mode can also be satisfied by the union JSON envelope
    returned as a text part, parsed via the union processor.
    """

    def return_apple_as_text(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Tool mode is active (output tools are offered), yet we return the union envelope as
        # text rather than a tool call to exercise the auto-schema text fallback.
        assert info.model_request_parameters.output_mode == 'tool'
        assert info.output_tools
        text = '{"result": {"kind": "Apple", "data": {"color": "red"}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(return_apple_as_text), output_type=[Apple, Banana])
    result = agent.run_sync('What fruit is it?')
    assert result.output == snapshot(Apple(color='red'))


@pytest.mark.parametrize(
    'output_type',
    [
        pytest.param(NativeOutput([Literal['red', 'green'], Banana]), id='native'),
        pytest.param(PromptedOutput([Literal['red', 'green'], Banana]), id='prompted'),
        pytest.param([Literal['red', 'green'], Banana], id='tool-text-fallback'),
    ],
)
def test_output_type_union_literal_member(output_type: OutputSpec[Literal['red', 'green'] | Banana]):
    """A union output picking its `Literal` member returns the value instead of raising `TypeError`
    from `isinstance`, which can't check a `Literal`.
    """

    def return_literal(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = '{"result": {"kind": "Literal", "data": {"response": "green"}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(return_literal), output_type=output_type)
    result = agent.run_sync('What color is it?')
    assert result.output == 'green'


# The union output tests below use `FunctionModel`: union resolution runs on the response after it's parsed, so a
# recorded provider response would exercise nothing more.
class UnionPoint(TypedDict):
    x: int
    y: int


UnionUserId = NewType('UnionUserId', int)


def union_point_to_str(point: UnionPoint) -> str:
    return f'point {point["x"]},{point["y"]}'


def union_user_id_to_str(user_id: UnionUserId) -> str:
    return f'user {user_id}'


def union_counts_to_str(counts: dict[str, int]) -> str:
    return f'counts {len(counts)}'


def union_int_to_str(number: int) -> str:
    return f'int {number}'


@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'reversed_order',
    [
        pytest.param(False, id='as-listed'),
        pytest.param(True, id='reversed'),
    ],
)
@pytest.mark.parametrize(
    'output_functions,picks',
    [
        pytest.param(
            [union_point_to_str, union_counts_to_str],
            [
                ('UnionPoint', {'x': 1, 'y': 2}, 'point 1,2'),
                ('union_counts_to_str', {'counts': {'x': 1, 'y': 2}}, 'counts 2'),
            ],
            id='typed-dict-arg-next-to-dict-arg',
        ),
        pytest.param(
            [union_user_id_to_str, union_int_to_str],
            [
                ('union_user_id_to_str', {'user_id': 5}, 'user 5'),
                ('union_int_to_str', {'number': 5}, 'int 5'),
            ],
            id='new-type-arg-next-to-wrapped-type-arg',
        ),
    ],
)
def test_output_type_union_function_member_next_to_same_runtime_type_member(
    output_type_factory: Callable[[Any], Any],
    output_functions: list[Callable[..., str]],
    picks: list[tuple[str, dict[str, Any], str]],
    reversed_order: bool,
):
    """A `TypedDict` or `NewType` argument's function runs when the model picks it, and a sibling function whose
    argument takes the same runtime value (a plain `dict`, the type the `NewType` wraps) runs when the model picks that,
    in either union order.
    """
    responses = iter(json.dumps({'result': {'kind': kind, 'data': data}}) for kind, data, _ in picks)

    def return_next_member(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=next(responses))])

    members = output_functions[::-1] if reversed_order else output_functions
    agent = Agent(FunctionModel(return_next_member), output_type=output_type_factory(members))
    assert [agent.run_sync('Hello').output for _ in picks] == [expected for _, _, expected in picks]


class UnionGenericPoint(TypedDict, Generic[T]):
    x: T


def union_generic_point_to_str(point: UnionGenericPoint[int]) -> str:
    return f'generic point {point["x"]}'


@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'member,kind,data,expected',
    [
        pytest.param(UnionGenericPoint[int], 'UnionGenericPoint', {'response': {'x': 1}}, {'x': 1}, id='type'),
        pytest.param(
            union_generic_point_to_str,
            'union_generic_point_to_str',
            {'point': {'x': 1}},
            'generic point 1',
            id='function-arg',
        ),
    ],
)
def test_output_type_union_generic_typed_dict_member(
    output_type_factory: Callable[[Any], Any],
    member: Any,
    kind: str,
    data: dict[str, Any],
    expected: Any,
):
    """A union picking a parametrized generic `TypedDict` member, or an output function whose argument is one,
    returns the dict or runs the function, instead of raising `TypeError` because `isinstance` can't check a
    `TypedDict`.
    """

    def return_member(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=json.dumps({'result': {'kind': kind, 'data': data}}))])

    agent = Agent(FunctionModel(return_member), output_type=output_type_factory([member, Banana]))
    assert agent.run_sync('Hello').output == expected


def replace_output_with_union_point(
    ctx: RunContext[Any], /, *, output_context: OutputContext, output: Any
) -> UnionPoint:
    return {'x': 1, 'y': 2}


def replace_output_with_banana(ctx: RunContext[Any], /, *, output_context: OutputContext, output: Any) -> Banana:
    return Banana(length=1)


@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'kind,data,capabilities,expected',
    [
        pytest.param('UnionPoint', {'x': 1, 'y': 2}, [], {'x': 1, 'y': 2}, id='picked'),
        pytest.param(
            'Banana',
            {'length': 1.0},
            [Hooks(before_output_process=replace_output_with_union_point)],
            {'x': 1, 'y': 2},
            id='replaced-by-hook',
        ),
        pytest.param(
            'UnionPoint',
            {'x': 1, 'y': 2},
            [Hooks(before_output_process=replace_output_with_banana)],
            Banana(length=1),
            id='replaced-by-hook-with-other-member',
        ),
    ],
)
def test_output_type_union_typed_dict_member_next_to_dict_arg_function(
    output_type_factory: Callable[[Any], Any],
    kind: str,
    data: dict[str, Any],
    capabilities: list[AbstractCapability[Any]],
    expected: Any,
):
    """A union's `TypedDict` member returns its dict instead of a sibling output function, whose argument is a plain
    `dict`, running on it. That holds when the model picks the member, and when a hook replaces the output with a
    dict: resolving a value takes the first member in union order whose type matches it, as it does for a
    `dict[str, int]` member. A value that isn't a dict goes past the `TypedDict` member to the member it matches.
    """

    def return_member(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=json.dumps({'result': {'kind': kind, 'data': data}}))])

    agent = Agent(
        FunctionModel(return_member),
        output_type=output_type_factory([UnionPoint, union_counts_to_str, Banana]),
        capabilities=capabilities,
    )
    assert agent.run_sync('Hello').output == expected


UnionIntsAlias = TypeAliasType('UnionIntsAlias', list[T], type_params=(T,))
UnionAliasedIds = NewType('UnionAliasedIds', UnionIntsAlias[int])


def union_aliased_ids_to_str(ids: UnionAliasedIds) -> str:
    return f'ids {ids}'


UnionFinalId = NewType('UnionFinalId', Final[int])


def union_final_id_to_str(final_id: UnionFinalId) -> str:
    # The union never runs this function: its argument's type matches no value.
    return f'final id {final_id}'  # pragma: no cover


def recover_output_with_banana(
    ctx: RunContext[Any],
    /,
    *,
    output_context: OutputContext,
    output: str | dict[str, Any],
    error: ValidationError | ModelRetry,
) -> Banana:
    return Banana(length=1)


UNION_ALIASED_IDS_PICKED = json.dumps({'result': {'kind': 'union_aliased_ids_to_str', 'data': {'ids': [1, 2]}}})
UNION_FINAL_ID_PICKED = json.dumps({'result': {'kind': 'union_final_id_to_str', 'data': {'final_id': 5}}})


@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'output_function,text,capabilities,expected',
    [
        pytest.param(union_aliased_ids_to_str, UNION_ALIASED_IDS_PICKED, [], 'ids [1, 2]', id='generic-alias-picked'),
        pytest.param(
            union_aliased_ids_to_str,
            'not json',
            [Hooks(output_validate_error=recover_output_with_banana)],
            Banana(length=1),
            id='generic-alias-recovered',
        ),
        pytest.param(
            union_aliased_ids_to_str,
            UNION_ALIASED_IDS_PICKED,
            [Hooks(before_output_process=replace_output_with_banana)],
            Banana(length=1),
            id='generic-alias-replaced-by-hook',
        ),
        pytest.param(union_final_id_to_str, UNION_FINAL_ID_PICKED, [], 5, id='uncheckable-picked'),
        pytest.param(
            union_final_id_to_str,
            'not json',
            [Hooks(output_validate_error=recover_output_with_banana)],
            Banana(length=1),
            id='uncheckable-recovered',
        ),
        pytest.param(
            union_final_id_to_str,
            UNION_FINAL_ID_PICKED,
            [Hooks(before_output_process=replace_output_with_banana)],
            Banana(length=1),
            id='uncheckable-replaced-by-hook',
        ),
    ],
)
def test_output_type_union_new_type_member_over_alias_or_uncheckable_type(
    output_type_factory: Callable[[Any], Any],
    output_function: Callable[..., str],
    text: str,
    capabilities: list[AbstractCapability[Any]],
    expected: Any,
):
    """A union member whose `NewType` argument wraps a generic type alias matches the values of the type it aliases:
    picking it runs the function. One that wraps a type neither `isinstance` nor its origin can check, such as
    `Final[int]`, matches no value instead of raising `TypeError`: picking it returns the validated argument without
    running the function. Either way, error recovery or a hook replacing the output with another member returns that
    member.

    The `uncheckable-*` cases cover the `NewType` guard that turns the wrapped type's `TypeError` into no match.
    """

    def return_text(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(
        FunctionModel(return_text),
        output_type=output_type_factory([output_function, Banana]),
        capabilities=capabilities,
    )
    assert agent.run_sync('Hello').output == expected


UnionGenericPointAlias = TypeAliasType('UnionGenericPointAlias', UnionGenericPoint[T], type_params=(T,))
UnionPointAlias = TypeAliasType('UnionPointAlias', UnionPoint)
UnionMaybe = TypeAliasType('UnionMaybe', T | None, type_params=(T,))


class UnionGenericBox(BaseModel, Generic[T]):
    value: T


UnionGenericBoxAlias = TypeAliasType('UnionGenericBoxAlias', UnionGenericBox[T], type_params=(T,))


def union_optional_point_to_str(point: Optional[UnionPoint]) -> str:  # noqa: UP045
    return f'optional point {point}'


def union_point_or_none_to_str(point: UnionPoint | None) -> str:
    return f'point or none {point}'


def union_optional_ints_to_str(ints: Optional[list[int]]) -> str:  # noqa: UP045
    return f'optional ints {ints}'


def union_optional_color_to_str(color: Optional[Literal['red', 'green']]) -> str:  # noqa: UP045
    return f'optional color {color}'


def union_optional_user_id_to_str(user_id: Optional[UnionUserId]) -> str:  # noqa: UP045
    return f'optional user {user_id}'


def union_generic_point_alias_to_str(point: UnionGenericPointAlias[int]) -> str:
    return f'generic point alias {point}'


def union_ints_alias_to_str(ids: UnionIntsAlias[int]) -> str:
    return f'ints alias {ids}'


def union_generic_box_alias_to_str(box: UnionGenericBoxAlias[int]) -> str:
    return f'generic box alias {box}'


def union_maybe_to_str(number: UnionMaybe[int]) -> str:
    return f'maybe {number}'


def union_point_alias_to_str(point: UnionPointAlias) -> str:
    return f'point alias {point}'


@pytest.mark.parametrize(
    'replaced_by_hook',
    [
        pytest.param(False, id='picked'),
        pytest.param(True, id='replaced-by-hook'),
    ],
)
@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'output_function,kind,data,argument,expected',
    [
        pytest.param(
            union_point_to_str, 'UnionPoint', {'x': 1, 'y': 2}, {'x': 1, 'y': 2}, 'point 1,2', id='typed-dict-arg'
        ),
        pytest.param(union_user_id_to_str, 'union_user_id_to_str', {'user_id': 5}, 5, 'user 5', id='new-type-arg'),
        pytest.param(
            union_optional_point_to_str,
            'union_optional_point_to_str',
            {'point': {'x': 1, 'y': 2}},
            {'x': 1, 'y': 2},
            "optional point {'x': 1, 'y': 2}",
            id='optional-typed-dict-arg',
        ),
        pytest.param(
            union_point_or_none_to_str,
            'union_point_or_none_to_str',
            {'point': {'x': 1, 'y': 2}},
            {'x': 1, 'y': 2},
            "point or none {'x': 1, 'y': 2}",
            id='typed-dict-or-none-arg',
        ),
        pytest.param(
            union_point_or_none_to_str,
            'union_point_or_none_to_str',
            {'point': None},
            None,
            'point or none None',
            id='typed-dict-or-none-arg-none',
        ),
        pytest.param(
            union_optional_ints_to_str,
            'union_optional_ints_to_str',
            {'ints': [1, 2]},
            [1, 2],
            'optional ints [1, 2]',
            id='optional-list-arg',
        ),
        pytest.param(
            union_optional_color_to_str,
            'union_optional_color_to_str',
            {'color': 'red'},
            'red',
            'optional color red',
            id='optional-literal-arg',
        ),
        pytest.param(
            union_optional_user_id_to_str,
            'union_optional_user_id_to_str',
            {'user_id': 5},
            5,
            'optional user 5',
            id='optional-new-type-arg',
        ),
        pytest.param(
            union_generic_point_alias_to_str,
            'union_generic_point_alias_to_str',
            {'point': {'x': 1}},
            {'x': 1},
            "generic point alias {'x': 1}",
            id='generic-typed-dict-alias-arg',
        ),
        pytest.param(
            union_ints_alias_to_str,
            'union_ints_alias_to_str',
            {'ids': [1, 2]},
            [1, 2],
            'ints alias [1, 2]',
            id='generic-list-alias-arg',
        ),
        pytest.param(
            union_generic_box_alias_to_str,
            'union_generic_box_alias_to_str',
            {'box': {'value': 1}},
            UnionGenericBox[int](value=1),
            'generic box alias value=1',
            id='generic-model-alias-arg',
        ),
        pytest.param(
            union_maybe_to_str, 'union_maybe_to_str', {'number': 5}, 5, 'maybe 5', id='generic-optional-alias-arg'
        ),
        pytest.param(
            union_point_alias_to_str,
            'union_point_alias_to_str',
            {'point': {'x': 1, 'y': 2}},
            {'x': 1, 'y': 2},
            "point alias {'x': 1, 'y': 2}",
            id='alias-arg',
        ),
    ],
)
def test_output_type_union_function_member_runtime_uncheckable_arg(
    output_type_factory: Callable[[Any], Any],
    output_function: Callable[..., str],
    kind: str,
    data: dict[str, object],
    argument: object,
    expected: str,
    replaced_by_hook: bool,
):
    """A union output picking an output function whose argument is a `TypedDict`, a `NewType`, optional
    (`Optional[X]` or `X | None`) or a type alias, generic or not, runs the function, instead of returning its validated
    argument or raising `TypeError` because `isinstance` can't check those types.

    The function also runs when the model picks another member and a hook replaces that output with the function's
    argument, which makes the union resolve the member by value.
    """

    def replace_output_with_argument(ctx: RunContext[Any], /, *, output_context: OutputContext, output: Any) -> object:
        return argument

    sent_kind, sent_data = ('Banana', {'length': 1.0}) if replaced_by_hook else (kind, data)

    def return_member(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = json.dumps({'result': {'kind': sent_kind, 'data': sent_data}})
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(
        FunctionModel(return_member),
        output_type=output_type_factory([output_function, Banana]),
        capabilities=[Hooks(before_output_process=replace_output_with_argument)] if replaced_by_hook else [],
    )
    result = agent.run_sync('Hello')
    assert result.output == expected


@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'output_function,data,expected',
    [
        pytest.param(
            union_point_or_none_to_str,
            {'point': {'x': 1, 'y': 2}},
            "point or none {'x': 1, 'y': 2}",
            id='typed-dict-or-none-arg',
        ),
        pytest.param(union_ints_alias_to_str, {'ids': [1, 2]}, 'ints alias [1, 2]', id='generic-list-alias-arg'),
    ],
)
async def test_output_type_union_function_member_optional_or_alias_arg_streamed(
    output_type_factory: Callable[[Any], Any],
    output_function: Callable[..., str],
    data: dict[str, object],
    expected: str,
):
    """When streaming, a union output function whose argument is optional or a type alias runs on every partial
    output and on the final one, instead of the partial argument passing through or `TypeError` being raised.
    """
    text = json.dumps({'result': {'kind': output_function.__name__, 'data': data}})

    async def stream_member(_: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        for start in range(0, len(text), 8):
            yield text[start : start + 8]

    agent = Agent(
        FunctionModel(stream_function=stream_member), output_type=output_type_factory([output_function, Banana])
    )
    async with agent.run_stream('Hello') as result:
        outputs = [output async for output in result.stream_output(debounce_by=None)]
    assert outputs[-1] == expected
    assert all(isinstance(output, str) for output in outputs)


UnionIntsListAlias = TypeAliasType('UnionIntsListAlias', list[int])
UnionFinalAlias = TypeAliasType('UnionFinalAlias', Final[int])


def union_ints_to_str(ids: list[int]) -> str:
    return f'ints {ids}'


def union_final_alias_to_str(final_id: UnionFinalAlias) -> str:
    # The union never runs this function: its argument's type matches no value.
    return f'final alias {final_id}'  # pragma: no cover


def replace_output_with_ints(ctx: RunContext[Any], /, *, output_context: OutputContext, output: Any) -> list[int]:
    return [1, 2]


@pytest.mark.parametrize(
    'output_type_factory',
    [
        pytest.param(NativeOutput, id='native'),
        pytest.param(PromptedOutput, id='prompted'),
    ],
)
@pytest.mark.parametrize(
    'members,kind,data,capabilities,expected',
    [
        pytest.param(
            [UnionIntsAlias[int], Banana], 'UnionIntsAlias', {'response': [1, 2]}, [], [1, 2], id='generic-alias-picked'
        ),
        pytest.param(
            [UnionIntsListAlias, union_ints_to_str, Banana],
            'Banana',
            {'length': 1.0},
            [Hooks(before_output_process=replace_output_with_ints)],
            [1, 2],
            id='alias-before-function-replaced-by-hook',
        ),
        pytest.param(
            [union_ints_to_str, UnionIntsListAlias, Banana],
            'Banana',
            {'length': 1.0},
            [Hooks(before_output_process=replace_output_with_ints)],
            'ints [1, 2]',
            id='function-before-alias-replaced-by-hook',
        ),
        pytest.param(
            [union_point_or_none_to_str, Banana],
            'union_point_or_none_to_str',
            {'point': {'x': 1, 'y': 2}},
            [Hooks(before_output_process=replace_output_with_banana)],
            Banana(length=1),
            id='optional-function-replaced-by-other-member',
        ),
        pytest.param(
            [union_final_alias_to_str, Banana],
            'union_final_alias_to_str',
            {'final_id': 5},
            [],
            5,
            id='uncheckable-alias',
        ),
    ],
)
def test_output_type_union_alias_or_optional_member(
    output_type_factory: Callable[[Any], Any],
    members: list[object],
    kind: str,
    data: dict[str, object],
    capabilities: list[AbstractCapability[Any]],
    expected: object,
):
    """A union's type alias member matches what the type it aliases matches. Picking a generic alias member returns
    its value instead of raising `TypeError`, and a value a hook returns goes to the first member in union order that
    matches it, an alias member included, as it would for the type the alias stands for. An optional argument's
    function doesn't take a value of another member's type.

    An alias over a type neither `isinstance` nor its origin can check, such as `Final[int]`, matches no value instead
    of raising `TypeError`: picking its function returns the validated argument, as for a `NewType` over such a type.
    """

    def return_member(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content=json.dumps({'result': {'kind': kind, 'data': data}}))])

    agent = Agent(FunctionModel(return_member), output_type=output_type_factory(members), capabilities=capabilities)
    assert agent.run_sync('Hello').output == expected


def test_output_type_union_text_fallback_invalid_data_retries():
    """When the union envelope text has the right `kind` but `data` that doesn't match that
    member's schema, validation fails and the model is re-prompted with the validation error.
    """

    calls = 0

    def model_fn(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Correct `kind`, but `data` is missing the required `color` field for `Apple`.
            text = '{"result": {"kind": "Apple", "data": {"length": 12.0}}}'
        else:
            text = '{"result": {"kind": "Apple", "data": {"color": "green"}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(model_fn), output_type=[Apple, Banana])
    result = agent.run_sync('What fruit is it?')
    assert result.output == snapshot(Apple(color='green'))
    assert calls == 2

    retry_parts = list(iter_message_parts(result.all_messages(), ModelRequest, RetryFeedbackPart))
    assert retry_parts == snapshot(
        [
            RetryFeedbackPart(
                content=[
                    {
                        'type': 'missing',
                        'loc': ('result', 'data', 'color'),
                        'msg': 'Field required',
                        'input': {'length': 12.0},
                    }
                ],
                retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                timestamp=IsDatetime(),
            )
        ]
    )


def test_output_type_union_text_fallback_invalid_kind_retries():
    """When the union envelope text carries a `kind` that doesn't match any allowed output type,
    the discriminated union fails to validate and the model is re-prompted.

    The same validation guards `PromptedOutput`, the realistic route to an invalid `kind`: there
    the envelope schema is only advertised in the prompt (its `const` discriminator is never
    enforced by the provider), so a weaker model can plausibly flub the `kind` value.
    """

    calls = 0

    def model_fn(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            # `kind` is not one of the allowed discriminator values (`Apple` / `Banana`).
            text = '{"result": {"kind": "Cherry", "data": {"color": "red"}}}'
        else:
            text = '{"result": {"kind": "Banana", "data": {"length": 6.0}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(model_fn), output_type=[Apple, Banana])
    result = agent.run_sync('What fruit is it?')
    assert result.output == snapshot(Banana(length=6.0))
    assert calls == 2

    retry_parts = list(iter_message_parts(result.all_messages(), ModelRequest, RetryFeedbackPart))
    assert retry_parts == snapshot(
        [
            RetryFeedbackPart(
                content=[
                    {
                        'type': 'literal_error',
                        'loc': ('result', 'kind'),
                        'msg': "Input should be 'Apple' or 'Banana'",
                        'input': 'Cherry',
                    }
                ],
                retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                timestamp=IsDatetime(),
            )
        ]
    )


def test_prompted_output_union_invalid_kind_retries():
    """`PromptedOutput` is the realistic route to an unknown `kind`: the envelope schema is only
    advertised in the prompt (no output tools, no provider-enforced `const` discriminator), so a
    model can plausibly emit a `kind` outside the registered set. The shared `UnionOutputProcessor`
    must still reject it as a regular `ValidationError` and re-prompt, exactly as the tool-mode text
    fallback does in `test_output_type_union_text_fallback_invalid_kind_retries`.
    """

    calls = 0

    def model_fn(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        # Prompted mode, not the tool-mode text fallback: no output tools are offered.
        assert info.model_request_parameters.output_mode == 'prompted'
        assert not info.output_tools
        if calls == 1:
            # `kind` is not one of the allowed discriminator values (`Apple` / `Banana`).
            text = '{"result": {"kind": "Cherry", "data": {"color": "red"}}}'
        else:
            text = '{"result": {"kind": "Banana", "data": {"length": 6.0}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(model_fn), output_type=PromptedOutput([Apple, Banana]))
    result = agent.run_sync('What fruit is it?')
    assert result.output == snapshot(Banana(length=6.0))
    assert calls == 2

    retry_parts = list(iter_message_parts(result.all_messages(), ModelRequest, RetryFeedbackPart))
    assert retry_parts == snapshot(
        [
            RetryFeedbackPart(
                content=[
                    {
                        'type': 'literal_error',
                        'loc': ('result', 'kind'),
                        'msg': "Input should be 'Apple' or 'Banana'",
                        'input': 'Cherry',
                    }
                ],
                retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                timestamp=IsDatetime(),
            )
        ]
    )


@pytest.mark.parametrize(
    'output_type,output_mode',
    [
        pytest.param(NativeOutput([Apple, Banana]), 'native', id='native'),
        pytest.param(PromptedOutput([Apple, Banana]), 'prompted', id='prompted'),
    ],
)
def test_native_and_prompted_output_union_invalid_data_retries(
    output_type: OutputSpec[Apple | Banana], output_mode: str
):
    """When a `NativeOutput` or `PromptedOutput` union envelope has the right `kind` but `data` that
    doesn't match that member's schema, the re-prompt error is rooted under the envelope path
    (`result.data`), matching the envelope-level errors for an invalid `kind`, so the failing input
    is kept when the retry feedback is rendered for the model.
    """

    calls = 0

    def model_fn(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        assert info.model_request_parameters.output_mode == output_mode
        if calls == 1:
            # Correct `kind`, but `data` has `length` as a string where `Banana` requires a float.
            text = '{"result": {"kind": "Banana", "data": {"length": "long"}}}'
        else:
            text = '{"result": {"kind": "Banana", "data": {"length": 6.0}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(model_fn), output_type=output_type)
    result = agent.run_sync('What fruit is it?')
    assert result.output == snapshot(Banana(length=6.0))
    assert calls == 2

    retry_parts = list(iter_message_parts(result.all_messages(), ModelRequest, RetryFeedbackPart))
    assert retry_parts == snapshot(
        [
            RetryFeedbackPart(
                content=[
                    {
                        'type': 'float_parsing',
                        'loc': ('result', 'data', 'length'),
                        'msg': 'Input should be a valid number, unable to parse string as a number',
                        'input': 'long',
                    }
                ],
                retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                timestamp=IsDatetime(),
            )
        ]
    )
    assert '"input":"long"' in retry_parts[0].model_response()


def test_output_type_union_text_fallback_invalid_kind_exhausts_retries():
    """When the union envelope text keeps carrying an unknown `kind` past the retry budget, the
    run raises `UnexpectedModelBehavior` — the invalid `kind` is fully absorbed by the retry
    machinery and never surfaces as a raw `KeyError` from the `_processors` lookup.
    """

    def return_invalid_kind(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        text = '{"result": {"kind": "Cherry", "data": {"color": "red"}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    agent = Agent(FunctionModel(return_invalid_kind), output_type=[Apple, Banana], retries={'output': 1})
    # `pytest.raises(UnexpectedModelBehavior)` would not catch a `KeyError`, so reaching this
    # means the bad `kind` was routed through retry exhaustion, not the old crash path.
    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(1\)'):
        agent.run_sync('What fruit is it?')


def test_output_type_structured_dict_validates_against_schema():
    """Output that doesn't match the `StructuredDict` schema is sent back to the model, which can then fix it.

    No provider can be made to send output that breaks the schema on demand, so this is a unit test, not a VCR test.
    """
    Verdict = StructuredDict(
        {
            'type': 'object',
            'properties': {
                'verdict': {'enum': ['pass', 'fail']},
                'findings': {'type': 'array', 'items': {'type': 'object', 'properties': {'line': {'type': 'integer'}}}},
            },
            'required': ['verdict'],
            'additionalProperties': False,
        },
        validate=True,
    )
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args = {'totally': 'wrong', 'findings': [{'line': '7'}]}
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            args = {'verdict': 'pass', 'findings': [{'line': 7}]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    agent = Agent(FunctionModel(call_tool), output_type=Verdict)
    result = agent.run_sync('Review this')

    assert result.output == snapshot({'verdict': 'pass', 'findings': [{'line': 7}]})
    assert retry_messages == snapshot(
        [
            '{"error":[{"type":"json_schema_mismatch","loc":[],"msg":"Output does not match the JSON schema: \'verdict\' is a required property; Additional properties are not allowed (\'totally\' was unexpected); at `findings.0.line`: \'7\' is not of type \'integer\'","input":{"totally":"wrong","findings":[{"line":"7"}]}}]}'
        ]
    )


def test_output_type_structured_dict_does_not_convert_values():
    """`StructuredDict` returns the JSON the model sent, so a string where the schema wants an integer is an error.

    No provider can be made to send output that breaks the schema on demand, so this is a unit test, not a VCR test.
    """
    Count = StructuredDict(
        {'type': 'object', 'properties': {'count': {'type': 'integer'}}, 'required': ['count']}, validate=True
    )
    agent = Agent(TestModel(custom_output_args={'count': '42'}), output_type=Count, retries=0)

    with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(0\)'):
        agent.run_sync('Count')


def test_output_type_structured_dict_is_not_validated_by_default():
    """Without `validate=True`, `StructuredDict` accepts any object, as it always has.

    No provider can be made to send output that breaks the schema on demand, so this is a unit test, not a VCR test.
    """
    Count = StructuredDict({'type': 'object', 'properties': {'count': {'type': 'integer'}}, 'required': ['count']})
    agent = Agent(TestModel(custom_output_args={'total': 'many'}), output_type=Count)

    assert agent.run_sync('Count').output == snapshot({'total': 'many'})


def test_structured_dict_validate_requires_jsonschema(monkeypatch: pytest.MonkeyPatch):
    """`validate=True` without the `jsonschema` extra names the extra to install.

    It simulates a missing optional dependency, which a recorded request can't, so this is a unit test.
    """
    monkeypatch.setitem(sys.modules, 'jsonschema.validators', None)

    with pytest.raises(UserError, match=r'requires the `jsonschema` package'):
        StructuredDict({'type': 'object'}, validate=True)


def test_output_type_structured_dict_validates_ref_siblings():
    """A `$ref`'s sibling keywords still apply when validating, though the schema sent to the model inlines `$defs`.

    No provider can be made to send output that breaks the schema on demand, so this is a unit test, not a VCR test.
    """
    Payment = StructuredDict(
        {
            'type': 'object',
            '$defs': {'Limit': {'type': 'integer', 'maximum': 100}},
            'properties': {'amount': {'$ref': '#/$defs/Limit', 'maximum': 10}},
            'required': ['amount'],
        },
        validate=True,
    )
    agent = Agent(TestModel(custom_output_args={'amount': 50}), output_type=Payment, retries=0)

    with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(0\)'):
        agent.run_sync('Pay')


def test_output_type_structured_dict_refuses_non_finite_numbers():
    """NaN passes `minimum` and `maximum` checks, so `validate=True` refuses non-finite numbers itself.

    No provider can be made to send output that breaks the schema on demand, so this is a unit test, not a VCR test.
    """
    Score = StructuredDict(
        {'type': 'object', 'properties': {'score': {'type': 'number', 'minimum': 0, 'maximum': 1}}}, validate=True
    )
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args = {'score': float('nan')}
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            args = {'score': 0.5}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    result = Agent(FunctionModel(call_tool), output_type=Score).run_sync('Score')

    assert result.output == snapshot({'score': 0.5})
    assert retry_messages == snapshot(
        [
            '{"error":[{"type":"json_schema_mismatch","loc":[],"msg":"Output does not match the JSON schema: at `score`: nan is not a finite number","input":{"score":null}}]}'
        ]
    )


def test_structured_dict_validate_checks_patterns_in_linear_time(monkeypatch: pytest.MonkeyPatch):
    """Pattern keywords never reach Python's backtracking `re`, so crafted output can't stall the run.

    `jsonschema` calls `re.search` for `pattern`, `patternProperties` and `additionalProperties`; with that replaced by
    a function that fails the test, the output is still checked, and refused. It feeds deliberately crafted output,
    which no provider sends on demand, so this is a unit test.
    """

    def backtracking_search(pattern: str, string: str) -> None:  # pragma: no cover
        raise AssertionError(f'`jsonschema` matched {pattern!r} with Python `re`')

    for module in ('jsonschema._keywords', 'jsonschema._utils'):
        monkeypatch.setattr(f'{module}.re', SimpleNamespace(search=backtracking_search))

    Code = StructuredDict(
        {
            'type': 'object',
            'properties': {'code': {'type': 'string', 'pattern': '^(a+)+$'}, 'default': {'pattern': '^(b+)+$'}},
            'patternProperties': {'^(x+)+$': {'type': 'integer'}},
            'additionalProperties': False,
        },
        validate=True,
    )
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args = {'code': 'aaa!', 'default': 'bbb!', 'xxx!': 1}
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            args = {'code': 'aaa', 'default': 'bbb', 'xxx': 1}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    result = Agent(FunctionModel(call_tool), output_type=Code).run_sync('Code')

    assert result.output == snapshot({'code': 'aaa', 'default': 'bbb', 'xxx': 1})
    assert retry_messages == snapshot(
        [
            '{"error":[{"type":"json_schema_mismatch","loc":[],"msg":"Output does not match the JSON schema: Additional properties are not allowed (\'xxx!\' was unexpected); at `code`: \'aaa!\' does not match \'^(a+)+$\'; at `default`: \'bbb!\' does not match \'^(b+)+$\'","input":{"code":"aaa!","default":"bbb!","xxx!":1}}]}'
        ]
    )


def test_output_type_structured_dict_accepts_output_matching_patterns():
    """Pattern keywords pass values they don't apply to, and descend into the subschemas of matching keys.

    It feeds output shaped to reach each keyword's branches, which no provider sends on demand, so this is a unit test.
    """
    Record = StructuredDict(
        {
            'type': 'object',
            'properties': {
                'count': {'pattern': '^a'},
                'labels': {
                    'patternProperties': {'^a': {'type': 'integer'}},
                    'additionalProperties': {'type': 'string'},
                },
                'items': {'patternProperties': {'^a': True}, 'additionalProperties': False},
            },
        },
        validate=True,
    )
    output = {'count': 5, 'labels': {'ab': 1, 'z': 'ok'}, 'items': [1]}
    agent = Agent(TestModel(custom_output_args=output), output_type=Record)

    assert agent.run_sync('Record').output == output


def test_output_type_structured_dict_checks_patterns_with_unevaluated_properties():
    """A plain `pattern` with `unevaluatedProperties` is allowed and still checked; only `patternProperties` is refused.

    It feeds deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    Code = StructuredDict(
        {
            'type': 'object',
            'properties': {'code': {'type': 'string', 'pattern': '^[A-Z]+$'}},
            'unevaluatedProperties': False,
        },
        validate=True,
    )
    agent = Agent(TestModel(custom_output_args={'code': 'abc'}), output_type=Code, retries=0)

    with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(0\)'):
        agent.run_sync('Code')


@pytest.mark.parametrize(
    ('schema', 'match'),
    [
        pytest.param(
            {'type': 'object', 'properties': {'code': {'type': 'string', 'pattern': '(?=a)a'}}},
            r"does not support the pattern '\(\?=a\)a'",
            id='lookaround',
        ),
        pytest.param(
            {'type': 'object', 'patternProperties': {'^x+$': True}, 'unevaluatedProperties': False},
            'does not support `unevaluatedProperties` together with `patternProperties`',
            id='unevaluated-properties-with-patterns',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'a': {'type': 'strng'}}},
            'got an invalid JSON schema',
            id='invalid-schema',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'tags': {
                        '$schema': 'https://json-schema.org/draft/2019-09/schema',
                        'patternProperties': {'^(a+)+$': True},
                    }
                },
            },
            'supports `\\$schema` only at the top level',
            id='nested-dialect',
        ),
    ],
)
def test_structured_dict_validate_refuses_schemas_it_cannot_check_safely(schema: dict[str, Any], match: str):
    """Schemas that `validate=True` can't check correctly, or in linear time, are refused when it's created.

    A lookaround can't be compiled by the linear-time engine; `jsonschema` matches `patternProperties` with Python's
    `re` for `unevaluatedProperties`, and switches to its stock validator for a nested `$schema`. Each is a
    configuration error raised before any request, so this is a unit test.
    """
    with pytest.raises(UserError, match=match):
        StructuredDict(schema, validate=True)


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param(
            {
                '$schema': 'http://json-schema.org/draft-07/schema#',
                'type': 'object',
                'dependencies': {'$schema': {'required': ['version']}},
            },
            id='draft-7-dependencies',
        ),
        pytest.param({'type': 'object', 'dependentRequired': {'$schema': ['other']}}, id='dependent-required'),
    ],
)
def test_structured_dict_validate_allows_property_names_that_look_like_keywords(schema: dict[str, Any]):
    """Property-name maps like `dependencies` and `dependentRequired` aren't mistaken for nested dialects.

    It checks configurations that must not raise, before any request, so this is a unit test.
    """
    StructuredDict(schema, validate=True)


def test_output_type_structured_dict_checks_patterns_in_linear_time_through_a_root_reference():
    """A `$ref` to the schema's root keeps the linear-time `pattern` engine, even with a top-level `$schema`.

    `jsonschema` used to switch to its stock validator, which uses Python's backtracking `re`, on following such a
    reference. The engines differ on `$`: Python's also matches before a trailing newline, the linear-time engine's
    doesn't, so `'a\\n'` against `^a$` shows which one checked a value. It validates directly, as a model request can't
    carry a schema that references its own root, so this is a unit test.
    """
    adapter = TypeAdapter(
        StructuredDict(
            {
                '$schema': 'https://json-schema.org/draft/2020-12/schema',
                'type': 'object',
                'properties': {'child': {'$ref': '#'}, 'value': {'type': 'string', 'pattern': '^a$'}},
            },
            validate=True,
        )
    )

    assert adapter.validate_python({'child': {'value': 'a'}}) == {'child': {'value': 'a'}}
    with pytest.raises(ValidationError, match='does not match'):
        adapter.validate_python({'value': 'a\n'})
    # Through the reference, the same engine checks it.
    with pytest.raises(ValidationError, match='does not match'):
        adapter.validate_python({'child': {'value': 'a\n'}})


def test_output_type_structured_dict_explains_any_of_mismatches():
    """For an `anyOf` mismatch, the retry message names the closest branch's error, so the model can fix it.

    It feeds deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    Contact = StructuredDict(
        {
            'type': 'object',
            'properties': {
                'contact': {
                    'anyOf': [
                        {'type': 'object', 'properties': {'email': {'type': 'string'}}, 'required': ['email']},
                        {'type': 'string', 'pattern': '^[0-9]+$'},
                    ]
                }
            },
        },
        validate=True,
    )
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args: dict[str, Any] = {'contact': {'mail': 'a@b.c'}}
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            args = {'contact': {'email': 'a@b.c'}}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    Agent(FunctionModel(call_tool), output_type=Contact).run_sync('Contact')

    assert len(retry_messages) == 1
    assert 'is not valid under any of the given schemas (closest: at `contact`:' in retry_messages[0]


def test_output_type_structured_dict_refuses_nan_under_multiple_of():
    """NaN is refused before keywords like `multipleOf`, which would raise on it, are evaluated.

    It feeds deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    Step = StructuredDict({'type': 'object', 'properties': {'step': {'multipleOf': 0.5}}}, validate=True)
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            step = float('nan')
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            step = 1.5
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'step': step})])

    result = Agent(FunctionModel(call_tool), output_type=Step).run_sync('Step')

    assert result.output == snapshot({'step': 1.5})
    assert len(retry_messages) == 1
    assert 'nan is not a finite number' in retry_messages[0]


def test_output_type_structured_dict_refuses_numbers_too_large_to_check():
    """An integer beyond the float range under `multipleOf` is reported back to the model instead of crashing the run.

    It feeds deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    Step = StructuredDict({'type': 'object', 'properties': {'step': {'multipleOf': 0.5}}}, validate=True)
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            step = 10**400
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            step = 2
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'step': step})])

    result = Agent(FunctionModel(call_tool), output_type=Step).run_sync('Step')

    assert result.output == snapshot({'step': 2})
    assert len(retry_messages) == 1
    assert 'a number is too large to check against the schema' in retry_messages[0]


@pytest.mark.parametrize(
    'tags,valid',
    [
        pytest.param([{'a': 1}, {'a': 2}], True, id='unique-objects'),
        pytest.param([{'a': 1}, {'a': 1}], False, id='duplicate-objects'),
        pytest.param(
            [{'a': {'x': 1, 'y': 2}}, {'a': {'y': 2, 'x': 1}}], False, id='nested-objects-in-another-key-order'
        ),
        pytest.param([{'a': 1}, {'a': 1, 'b': 2}], True, id='objects-with-different-keys'),
        pytest.param([[1, 2], [2, 1]], True, id='arrays-in-another-order'),
        pytest.param([[1], [1.0]], False, id='arrays-with-equal-numbers'),
        pytest.param([1, 1.0], False, id='int-and-float'),
        pytest.param([1, True], True, id='one-and-true'),
        pytest.param([0, False], True, id='zero-and-false'),
        pytest.param([True, 1.0], True, id='true-and-float'),
        pytest.param([[1], [True]], True, id='nested-one-and-true'),
        pytest.param([{'a': 1}, {'a': True}], True, id='object-values-one-and-true'),
        pytest.param(['1', 1], True, id='string-and-number'),
        pytest.param([None, None], False, id='duplicate-nulls'),
        pytest.param([0, -0.0], False, id='zero-and-negative-zero'),
        pytest.param([0.5, 0.5], False, id='duplicate-fractions'),
        pytest.param([2**53, float(2**53)], False, id='large-int-and-equal-float'),
        pytest.param([2**53 + 1, float(2**53)], True, id='large-int-and-nearest-float'),
        pytest.param([2**60 + 1, 1.288229753919427e-231], True, id='int-and-float-with-the-same-bytes'),
        pytest.param([10**400, 10**400], False, id='duplicate-ints-beyond-float-range'),
        pytest.param([0, 2**61 - 1, 2 * (2**61 - 1)], True, id='ints-with-equal-python-hashes'),
        pytest.param('not an array', True, id='not-an-array'),
    ],
)
def test_structured_dict_validate_checks_unique_items_like_jsonschema(tags: Any, valid: bool):
    """`uniqueItems` treats the same items as equal as `jsonschema` does, though it no longer compares every pair.

    It feeds output shaped to reach each equality rule, which no provider sends on demand, so this is a unit test.
    """
    schema = {'type': 'object', 'properties': {'tags': {'uniqueItems': True}}}
    assert validator_for(schema)(schema).is_valid({'tags': tags}) is valid
    agent = Agent(
        TestModel(custom_output_args={'tags': tags}), output_type=StructuredDict(schema, validate=True), retries=0
    )

    if valid:
        assert agent.run_sync('Tag').output == {'tags': tags}
    else:
        with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
            agent.run_sync('Tag')


def test_structured_dict_validate_allows_duplicates_without_unique_items():
    """`uniqueItems: false` accepts repeated items, as `jsonschema` does.

    It feeds output with repeated items, which no provider sends on demand, so this is a unit test.
    """
    schema = {'type': 'object', 'properties': {'tags': {'uniqueItems': False}}}
    agent = Agent(
        TestModel(custom_output_args={'tags': [{'a': 1}, {'a': 1}]}), output_type=StructuredDict(schema, validate=True)
    )

    assert agent.run_sync('Tag').output == snapshot({'tags': [{'a': 1}, {'a': 1}]})


def test_structured_dict_validate_does_not_compare_unique_items_pairwise(monkeypatch: pytest.MonkeyPatch):
    """`uniqueItems` on objects never reaches `jsonschema`'s pairwise comparison, which is quadratic in the items.

    With `jsonschema`'s `uniq` replaced by a function that fails the test, unique and repeated objects are still
    told apart. It feeds deliberately repeated output, which no provider sends on demand, so this is a unit test.
    """

    def pairwise_uniq(container: object) -> bool:  # pragma: no cover
        raise AssertionError('`jsonschema` compared items pairwise')

    for module in ('jsonschema._keywords', 'jsonschema._utils'):
        monkeypatch.setattr(f'{module}.uniq', pairwise_uniq)

    Rows = StructuredDict(
        {'type': 'object', 'properties': {'rows': {'type': 'array', 'uniqueItems': True}}}, validate=True
    )
    rows = [{'id': index} for index in range(3)]
    unique = Agent(TestModel(custom_output_args={'rows': rows}), output_type=Rows)
    assert unique.run_sync('Rows').output == {'rows': rows}

    duplicated = Agent(TestModel(custom_output_args={'rows': [*rows, {'id': 0}]}), output_type=Rows, retries=0)
    with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
        duplicated.run_sync('Rows')


def test_structured_dict_validate_keys_unique_numbers_by_randomized_hash():
    """Integers that Python hashes alike get distinct `uniqueItems` keys, so a set of them stays linear to build.

    CPython hashes an integer as its value modulo `2**61 - 1`, so every multiple of it would land in one set bucket.
    How keys spread over hash buckets only shows through the public API as validation time, so this is a unit test
    of the private `_unique_key`.
    """
    keys = [_unique_key(index * (2**61 - 1)) for index in range(20_000)]
    assert len({hash(key) for key in keys}) == len(keys)


def test_structured_dict_validate_lists_a_bounded_number_of_problems(monkeypatch: pytest.MonkeyPatch):
    """Output with many schema errors gets a retry message listing only the first ones.

    Errors are taken from `jsonschema` lazily, so it stops after one more than the listed ones rather than collecting
    them all. It feeds deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    names = [f'field_{index}' for index in range(64)]
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'rows': {'type': 'array', 'items': {'type': 'object', 'required': names}}},
    }
    validator_class = validator_for(schema)
    required: Callable[..., Iterator[object]] = validator_class.VALIDATORS['required']
    reported: list[object] = []

    def record(error: object) -> object:
        reported.append(error)
        return error

    def counting_required(*args: object) -> Iterator[object]:
        # A lazy `map`, not a generator loop: validation abandons it early, so a loop's exit would never run.
        return map(record, required(*args))

    monkeypatch.setitem(validator_class.VALIDATORS, 'required', counting_required)
    Rows = StructuredDict(schema, validate=True)
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args: dict[str, Any] = {'rows': [{}] * 2}
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            args = {'rows': []}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    result = Agent(FunctionModel(call_tool), output_type=Rows).run_sync('Rows')

    assert result.output == snapshot({'rows': []})
    assert len(reported) == 21
    [retry_message] = retry_messages
    problems = json.loads(retry_message)['error'][0]['msg'].removeprefix('Output does not match the JSON schema: ')
    assert problems.split('; ') == snapshot(
        [
            "at `rows.0`: 'field_0' is a required property",
            "at `rows.0`: 'field_1' is a required property",
            "at `rows.0`: 'field_2' is a required property",
            "at `rows.0`: 'field_3' is a required property",
            "at `rows.0`: 'field_4' is a required property",
            "at `rows.0`: 'field_5' is a required property",
            "at `rows.0`: 'field_6' is a required property",
            "at `rows.0`: 'field_7' is a required property",
            "at `rows.0`: 'field_8' is a required property",
            "at `rows.0`: 'field_9' is a required property",
            "at `rows.0`: 'field_10' is a required property",
            "at `rows.0`: 'field_11' is a required property",
            "at `rows.0`: 'field_12' is a required property",
            "at `rows.0`: 'field_13' is a required property",
            "at `rows.0`: 'field_14' is a required property",
            "at `rows.0`: 'field_15' is a required property",
            "at `rows.0`: 'field_16' is a required property",
            "at `rows.0`: 'field_17' is a required property",
            "at `rows.0`: 'field_18' is a required property",
            "at `rows.0`: 'field_19' is a required property",
            '(only the first 20 problems are listed)',
        ]
    )


@pytest.mark.parametrize('combinator', ['anyOf', 'oneOf'])
def test_structured_dict_validate_keeps_a_bounded_number_of_branch_problems(
    monkeypatch: pytest.MonkeyPatch, combinator: str
):
    """An `anyOf`/`oneOf` branch with many schema errors has only its first ones collected, as an optional field's has.

    It feeds deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    names = [f'field_{index}' for index in range(64)]
    rows_schema = {'type': 'array', 'items': {'type': 'object', 'required': names}}
    schema: dict[str, Any] = {
        'type': 'object',
        'properties': {'rows': {combinator: [rows_schema, {'type': 'null'}]}},
    }
    validator_class = validator_for(schema)
    required: Callable[..., Iterator[object]] = validator_class.VALIDATORS['required']
    reported: list[object] = []

    def record(error: object) -> object:
        reported.append(error)
        return error

    def counting_required(*args: object) -> Iterator[object]:
        # A lazy `map`, not a generator loop: validation abandons it early, so a loop's exit would never run.
        return map(record, required(*args))

    monkeypatch.setitem(validator_class.VALIDATORS, 'required', counting_required)
    rows: list[dict[str, Any]] = [{}, {}]
    agent = Agent(
        TestModel(custom_output_args={'rows': rows}),
        output_type=StructuredDict(schema, validate=True),
        retries=0,
    )

    with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
        agent.run_sync('Rows')
    assert len(reported) == 21


def test_structured_dict_validate_ignores_any_of_and_one_of_in_draft_3():
    """Draft 3 has no `anyOf` or `oneOf`, so they're ignored there, as `jsonschema` does.

    It feeds output only a later dialect would reject, which no provider sends on demand, so this is a unit test.
    """
    schema = {
        '$schema': 'http://json-schema.org/draft-03/schema#',
        'type': 'object',
        'properties': {'n': {'anyOf': [{'type': 'string'}], 'oneOf': [{'type': 'string'}]}},
    }
    assert validator_for(schema)(schema).is_valid({'n': 1})
    agent = Agent(TestModel(custom_output_args={'n': 1}), output_type=StructuredDict(schema, validate=True))

    assert agent.run_sync('Count').output == {'n': 1}


def test_structured_dict_validate_one_of_rejects_output_valid_under_several_branches():
    """`oneOf` still rejects output that more than one branch accepts, and accepts output exactly one branch does.

    It feeds output shaped to match several branches, which no provider sends on demand, so this is a unit test.
    """
    schema = {'type': 'object', 'properties': {'n': {'oneOf': [{'type': 'integer'}, {'minimum': 0}]}}}
    retry_messages: list[str] = []

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args = {'n': 1}
        else:
            retry = messages[-1].parts[-1]
            assert isinstance(retry, ToolReturnPart)
            retry_messages.append(retry.model_response_str())
            args = {'n': -1}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    result = Agent(FunctionModel(call_tool), output_type=StructuredDict(schema, validate=True)).run_sync('Count')

    assert result.output == snapshot({'n': -1})
    [retry_message] = retry_messages
    assert json.loads(retry_message)['error'][0]['msg'] == snapshot(
        "Output does not match the JSON schema: at `n`: 1 is valid under each of {'minimum': 0}, {'type': 'integer'}"
    )


async def test_structured_dict_validate_streams_partial_output():
    """Partial outputs aren't schema-checked, so `stream_output()` yields them; the final output still is.

    It streams deliberately incomplete output, which no provider sends on demand, so this is a unit test.
    """
    Person = StructuredDict(
        {
            'type': 'object',
            'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
            'required': ['name', 'age'],
        },
        validate=True,
    )

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        assert info.output_tools is not None
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"name": "Ada"')}
        yield {0: DeltaToolCall(json_args=', "age": 36}')}

    agent = Agent(FunctionModel(stream_function=stream_function), output_type=Person)
    async with agent.run_stream('Who?') as result:
        outputs = [output async for output in result.stream_output(debounce_by=None)]

    assert outputs[0] == snapshot({'name': 'Ada'})
    assert outputs[-1] == snapshot({'name': 'Ada', 'age': 36})


async def test_structured_dict_validate_still_checks_the_final_streamed_output():
    """After partials skip the schema check, the complete streamed output is still checked.

    It streams deliberately invalid output, which no provider sends on demand, so this is a unit test.
    """
    Person = StructuredDict(
        {
            'type': 'object',
            'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
            'required': ['name', 'age'],
        },
        validate=True,
    )

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        assert info.output_tools is not None
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"name": "Ada"')}
        yield {0: DeltaToolCall(json_args=', "age": "36"}')}

    agent = Agent(FunctionModel(stream_function=stream_function), output_type=Person)
    with pytest.raises(UnexpectedModelBehavior, match='Output validation failed during streaming'):
        async with agent.run_stream('Who?') as result:
            async for _ in result.stream_output(debounce_by=None):
                pass


def test_structured_dict_validate_does_not_fetch_remote_refs():
    """A reference to a remote schema is never fetched; validating against one is a configuration error.

    It checks that no request is made, which a recorded request can't show, so this is a unit test.
    """
    Remote = StructuredDict(
        {'type': 'object', 'properties': {'item': {'$ref': 'http://127.0.0.1:9/private.json'}}}, validate=True
    )
    agent = Agent(TestModel(custom_output_args={'item': {}}), output_type=Remote)

    with pytest.raises(UserError, match='can only resolve references inside the schema'):
        agent.run_sync('Fetch')


def test_output_type_structured_dict_nested():
    """Test StructuredDict with nested JSON schemas using $ref - Issue #2466."""
    # Schema with nested $ref that pydantic's generator can't resolve
    CarDict = StructuredDict(
        {
            '$defs': {
                'Tire': {
                    'type': 'object',
                    'properties': {'brand': {'type': 'string'}, 'size': {'type': 'integer'}},
                    'required': ['brand', 'size'],
                }
            },
            'type': 'object',
            'properties': {
                'make': {'type': 'string'},
                'model': {'type': 'string'},
                'tires': {'type': 'array', 'items': {'$ref': '#/$defs/Tire'}},
            },
            'required': ['make', 'model', 'tires'],
        },
        name='Car',
        description='A car with tires',
    )

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        # Verify the output tool schema has been properly transformed
        # The $refs should be inlined by InlineDefsJsonSchemaTransformer
        output_tool = info.output_tools[0]
        schema = output_tool.parameters_json_schema
        assert schema is not None

        assert schema == snapshot(
            {
                'properties': {
                    'make': {'type': 'string'},
                    'model': {'type': 'string'},
                    'tires': {
                        'items': {
                            'properties': {'brand': {'type': 'string'}, 'size': {'type': 'integer'}},
                            'required': ['brand', 'size'],
                            'type': 'object',
                        },
                        'type': 'array',
                    },
                },
                'required': ['make', 'model', 'tires'],
                'title': 'Car',
                'type': 'object',
            }
        )

        return ModelResponse(
            parts=[
                ToolCallPart(
                    output_tool.name, {'make': 'Toyota', 'model': 'Camry', 'tires': [{'brand': 'Michelin', 'size': 17}]}
                )
            ]
        )

    agent = Agent(FunctionModel(call_tool), output_type=CarDict)

    result = agent.run_sync('Generate a car')

    assert result.output == snapshot({'make': 'Toyota', 'model': 'Camry', 'tires': [{'brand': 'Michelin', 'size': 17}]})


def test_structured_dict_recursive_refs():
    class Node(BaseModel):
        nodes: list['Node'] | dict[str, 'Node']

    schema = Node.model_json_schema()
    assert schema == snapshot(
        {
            '$defs': {
                'Node': {
                    'properties': {
                        'nodes': {
                            'anyOf': [
                                {'items': {'$ref': '#/$defs/Node'}, 'type': 'array'},
                                {'additionalProperties': {'$ref': '#/$defs/Node'}, 'type': 'object'},
                            ],
                            'title': 'Nodes',
                        }
                    },
                    'required': ['nodes'],
                    'title': 'Node',
                    'type': 'object',
                }
            },
            '$ref': '#/$defs/Node',
        }
    )
    with pytest.raises(
        UserError,
        match=re.escape(
            '`StructuredDict` does not currently support recursive `$ref`s and `$defs`. See https://github.com/pydantic/pydantic/issues/12145 for more information.'
        ),
    ):
        StructuredDict(schema)


def test_default_structured_output_mode():
    class Foo(BaseModel):
        bar: str

    tool_model = TestModel(profile=ModelProfile(default_structured_output_mode='tool'))
    native_model = TestModel(
        profile=ModelProfile(supports_json_schema_output=True, default_structured_output_mode='native'),
        custom_output_text=Foo(bar='baz').model_dump_json(),
    )
    prompted_model = TestModel(
        profile=ModelProfile(default_structured_output_mode='prompted'),
        custom_output_text=Foo(bar='baz').model_dump_json(),
    )

    tool_agent = Agent(tool_model, output_type=Foo)
    tool_agent.run_sync('Hello')
    assert tool_model.last_model_request_parameters is not None
    assert tool_model.last_model_request_parameters.output_mode == 'tool'
    assert tool_model.last_model_request_parameters.allow_text_output is False
    assert tool_model.last_model_request_parameters.output_object is None
    assert tool_model.last_model_request_parameters.output_tools == snapshot(
        [
            ToolDefinition(
                name='final_result',
                parameters_json_schema={
                    'properties': {'bar': {'type': 'string'}},
                    'required': ['bar'],
                    'title': 'Foo',
                    'type': 'object',
                },
                description='The final response which ends this conversation',
                kind='output',
                defer_loading=False,
                toolset_id='<output>',
            )
        ]
    )

    native_agent = Agent(native_model, output_type=Foo)
    native_agent.run_sync('Hello')
    assert native_model.last_model_request_parameters is not None
    assert native_model.last_model_request_parameters.output_mode == 'native'
    assert native_model.last_model_request_parameters.allow_text_output is True
    assert len(native_model.last_model_request_parameters.output_tools) == 0
    assert native_model.last_model_request_parameters.output_object == snapshot(
        OutputObjectDefinition(
            json_schema={
                'properties': {'bar': {'type': 'string'}},
                'required': ['bar'],
                'title': 'Foo',
                'type': 'object',
            },
            name='Foo',
        )
    )

    prompted_agent = Agent(prompted_model, output_type=Foo)
    prompted_agent.run_sync('Hello')
    assert prompted_model.last_model_request_parameters is not None
    assert prompted_model.last_model_request_parameters.output_mode == 'prompted'
    assert prompted_model.last_model_request_parameters.allow_text_output is True
    assert len(prompted_model.last_model_request_parameters.output_tools) == 0
    assert prompted_model.last_model_request_parameters.output_object == snapshot(
        OutputObjectDefinition(
            json_schema={
                'properties': {'bar': {'type': 'string'}},
                'required': ['bar'],
                'title': 'Foo',
                'type': 'object',
            },
            name='Foo',
        )
    )


def test_prompted_output():
    def return_city_location(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        text = CityLocation(city='Mexico City', country='Mexico').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    m = FunctionModel(return_city_location)

    class CityLocation(BaseModel):
        """Description from docstring."""

        city: str
        country: str

    agent = Agent(
        m,
        output_type=PromptedOutput(CityLocation, name='City & Country', description='Description from PromptedOutput'),
    )

    result = agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the capital of Mexico?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city":"Mexico City","country":"Mexico"}')],
                usage=RequestUsage(input_tokens=56, output_tokens=7),
                model_name='function:return_city_location:',
                model_id='function:function:return_city_location:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_prompted_output_with_template():
    def return_foo(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        text = Foo(bar='baz').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    m = FunctionModel(return_foo)

    class Foo(BaseModel):
        bar: str

    agent = Agent(m, output_type=PromptedOutput(Foo, template='Gimme some JSON:'))

    result = agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot(Foo(bar='baz'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the capital of Mexico?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"bar":"baz"}')],
                usage=RequestUsage(input_tokens=56, output_tokens=4),
                model_name='function:return_foo:',
                model_id='function:function:return_foo:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_prompted_output_with_template_and_instructions():
    def return_foo(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.instructions is not None
        assert 'Be helpful' in info.instructions
        assert 'Gimme some JSON:' in info.instructions
        text = Foo(bar='baz').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    m = FunctionModel(return_foo)

    class Foo(BaseModel):
        bar: str

    agent = Agent(m, instructions='Be helpful', output_type=PromptedOutput(Foo, template='Gimme some JSON:'))

    result = agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot(Foo(bar='baz'))


def test_prompted_output_with_template_false():
    def return_foo(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.model_request_parameters.prompted_output_template is False
        assert info.model_request_parameters.prompted_output_instructions is None
        assert info.instructions is None
        text = Foo(bar='baz').model_dump_json()
        return ModelResponse(parts=[TextPart(content=text)])

    m = FunctionModel(return_foo)

    class Foo(BaseModel):
        bar: str

    agent = Agent(m, output_type=PromptedOutput(Foo, template=False))

    result = agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot(Foo(bar='baz'))


def test_prompted_output_with_defs():
    class Foo(BaseModel):
        """Foo description"""

        foo: str

    class Bar(BaseModel):
        """Bar description"""

        bar: str

    class Baz(BaseModel):
        """Baz description"""

        baz: str

    class FooBar(BaseModel):
        """FooBar description"""

        foo: Foo
        bar: Bar

    class FooBaz(BaseModel):
        """FooBaz description"""

        foo: Foo
        baz: Baz

    def return_foo_bar(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        text = '{"result": {"kind": "FooBar", "data": {"foo": {"foo": "foo"}, "bar": {"bar": "bar"}}}}'
        return ModelResponse(parts=[TextPart(content=text)])

    m = FunctionModel(return_foo_bar)

    agent = Agent(
        m,
        output_type=PromptedOutput(
            [FooBar, FooBaz], name='FooBar or FooBaz', description='FooBar or FooBaz description'
        ),
    )

    result = agent.run_sync('What is foo?')
    assert result.output == snapshot(FooBar(foo=Foo(foo='foo'), bar=Bar(bar='bar')))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is foo?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(
                        content='{"result": {"kind": "FooBar", "data": {"foo": {"foo": "foo"}, "bar": {"bar": "bar"}}}}'
                    )
                ],
                usage=RequestUsage(input_tokens=53, output_tokens=17),
                model_name='function:return_foo_bar:',
                model_id='function:function:return_foo_bar:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_native_output():
    def return_city_location(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            text = '{"city": "Mexico City"}'
        else:
            text = '{"city": "Mexico City", "country": "Mexico"}'
        return ModelResponse(parts=[TextPart(content=text)])

    m = FunctionModel(return_city_location)

    class CityLocation(BaseModel):
        city: str
        country: str

    agent = Agent(
        m,
        output_type=NativeOutput(CityLocation),
    )

    result = agent.run_sync('What is the capital of Mexico?')
    assert result.output == snapshot(CityLocation(city='Mexico City', country='Mexico'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What is the capital of Mexico?',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city": "Mexico City"}')],
                usage=RequestUsage(input_tokens=56, output_tokens=5),
                model_name='function:return_city_location:',
                model_id='function:function:return_city_location:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content=[
                            ErrorDetails(
                                type='missing',
                                loc=('country',),
                                msg='Field required',
                                input={'city': 'Mexico City'},
                            ),
                        ],
                        retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city": "Mexico City", "country": "Mexico"}')],
                usage=RequestUsage(input_tokens=93, output_tokens=12),
                model_name='function:return_city_location:',
                model_id='function:function:return_city_location:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_native_output_strict_mode():
    class CityLocation(BaseModel):
        city: str
        country: str

    agent = Agent(output_type=NativeOutput(CityLocation, strict=True))
    output_schema = agent._output_schema  # pyright: ignore[reportPrivateUsage]
    assert isinstance(output_schema, NativeOutputSchema)
    assert output_schema.object_def is not None
    assert output_schema.object_def.strict


def test_prompted_output_function_with_retry():
    class Weather(BaseModel):
        temperature: float
        description: str

    def get_weather(city: str) -> Weather:
        if city != 'Mexico City':
            raise ModelRetry('City not found, I only know Mexico City')
        return Weather(temperature=28.7, description='sunny')

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        if len(messages) == 1:
            args_json = '{"city": "New York City"}'
        else:
            args_json = '{"city": "Mexico City"}'

        return ModelResponse(parts=[TextPart(content=args_json)])

    agent = Agent(FunctionModel(call_tool), output_type=PromptedOutput(get_weather))
    result = agent.run_sync('New York City')
    assert result.output == snapshot(Weather(temperature=28.7, description='sunny'))
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='New York City',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city": "New York City"}')],
                usage=RequestUsage(input_tokens=53, output_tokens=6),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='City not found, I only know Mexico City',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"city": "Mexico City"}')],
                usage=RequestUsage(input_tokens=82, output_tokens=11),
                model_name='function:call_tool:',
                model_id='function:function:call_tool:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_run_with_history_new():
    m = TestModel()

    agent = Agent(m, system_prompt='Foobar')

    @agent.tool_plain
    async def ret_a(x: str) -> str:
        return f'{x}-apple'

    result1 = agent.run_sync('Hello')
    assert result1.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ret_a', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ret_a', content='a-apple', tool_call_id=IsStr(), timestamp=IsNow(tz=UTC))
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"ret_a":"a-apple"}')],
                usage=RequestUsage(input_tokens=53, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # if we pass new_messages, system prompt is inserted before the message_history messages
    result2 = agent.run_sync('Hello again', message_history=result1.new_messages())
    assert result2.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ret_a', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ret_a', content='a-apple', tool_call_id=IsStr(), timestamp=IsNow(tz=UTC))
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"ret_a":"a-apple"}')],
                usage=RequestUsage(input_tokens=53, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Hello again', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"ret_a":"a-apple"}')],
                usage=RequestUsage(input_tokens=55, output_tokens=13),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result2.new_messages() == result2.all_messages()[-2:]
    assert result2.output == snapshot('{"ret_a":"a-apple"}')
    assert result2._output_tool_name == snapshot(None)  # pyright: ignore[reportPrivateUsage]
    assert result2.usage == snapshot(RunUsage(requests=1, input_tokens=55, output_tokens=13))
    new_msg_part_kinds = [(m.kind, [p.part_kind for p in m.parts]) for m in result2.all_messages()]
    assert new_msg_part_kinds == snapshot(
        [
            ('request', ['system-prompt', 'user-prompt']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
            ('response', ['text']),
            ('request', ['user-prompt']),
            ('response', ['text']),
        ]
    )
    assert result2.new_messages_json().startswith(b'[{"parts":[{"content":"Hello again",')

    # if we pass all_messages, system prompt is NOT inserted before the message_history messages,
    # so only one system prompt
    result3 = agent.run_sync('Hello again', message_history=result1.all_messages())
    # same as result2 except for datetimes
    assert result3.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ret_a', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ret_a', content='a-apple', tool_call_id=IsStr(), timestamp=IsNow(tz=UTC))
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"ret_a":"a-apple"}')],
                usage=RequestUsage(input_tokens=53, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='Hello again', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"ret_a":"a-apple"}')],
                usage=RequestUsage(input_tokens=55, output_tokens=13),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result3.new_messages() == result3.all_messages()[-2:]
    assert result3.output == snapshot('{"ret_a":"a-apple"}')
    assert result3._output_tool_name == snapshot(None)  # pyright: ignore[reportPrivateUsage]
    assert result3.usage == snapshot(RunUsage(requests=1, input_tokens=55, output_tokens=13))
    assert result3.timestamp == IsNow(tz=UTC)


def test_run_with_history_new_structured():
    m = TestModel()

    class Response(BaseModel):
        a: int

    agent = Agent(m, system_prompt='Foobar', output_type=Response)

    @agent.tool_plain
    async def ret_a(x: str) -> str:
        return f'{x}-apple'

    result1 = agent.run_sync('Hello')
    assert result1.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ret_a', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ret_a', content='a-apple', tool_call_id=IsStr(), timestamp=IsNow(tz=UTC))
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'a': 0}, tool_call_id=IsStr(), tool_kind='output')],
                usage=RequestUsage(input_tokens=53, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result2 = agent.run_sync('Hello again', message_history=result1.new_messages())
    assert result2.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='ret_a', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(tool_name='ret_a', content='a-apple', tool_call_id=IsStr(), timestamp=IsNow(tz=UTC))
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'a': 0}, tool_call_id=IsStr(), tool_kind='output')],
                usage=RequestUsage(input_tokens=53, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            # second call, notice no repeated system prompt
            ModelRequest(
                parts=[
                    UserPromptPart(content='Hello again', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='final_result', args={'a': 0}, tool_call_id=IsStr(), tool_kind='output')],
                usage=RequestUsage(input_tokens=59, output_tokens=13),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsNow(tz=UTC),
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result2.output == snapshot(Response(a=0))
    assert result2.new_messages() == result2.all_messages()[-3:]
    assert result2._output_tool_name == snapshot('final_result')  # pyright: ignore[reportPrivateUsage]
    assert result2.usage == snapshot(RunUsage(requests=1, input_tokens=59, output_tokens=13))
    new_msg_part_kinds = [(m.kind, [p.part_kind for p in m.parts]) for m in result2.all_messages()]
    assert new_msg_part_kinds == snapshot(
        [
            ('request', ['system-prompt', 'user-prompt']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
            ('request', ['user-prompt']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
        ]
    )
    assert result2.new_messages_json().startswith(b'[{"parts":[{"content":"Hello again",')


def test_run_with_history_ending_on_model_request_and_no_user_prompt():
    m = TestModel()
    agent = Agent(m)

    @agent.system_prompt(dynamic=True)
    async def system_prompt(ctx: RunContext) -> str:
        return f'System prompt: user prompt length = {len(ctx.prompt or [])}'

    messages: list[ModelMessage] = [
        ModelRequest(
            parts=[
                SystemPromptPart(content='System prompt', dynamic_ref=system_prompt.__qualname__),
                UserPromptPart(content=['Hello', ImageUrl('https://example.com/image.jpg')]),
                UserPromptPart(content='How goes it?'),
            ],
            instructions='Original instructions',
        ),
    ]

    @agent.instructions
    async def instructions(ctx: RunContext) -> str:
        assert ctx.prompt == ['Hello', ImageUrl('https://example.com/image.jpg'), 'How goes it?']
        return 'New instructions'

    result = agent.run_sync(message_history=messages)
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(
                        content='System prompt: user prompt length = 3',
                        timestamp=IsDatetime(),
                        dynamic_ref=IsStr(),
                    ),
                    UserPromptPart(
                        content=['Hello', ImageUrl(url='https://example.com/image.jpg')],
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='How goes it?',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                instructions='New instructions',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=61, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[-1:]


def test_run_with_history_ending_on_model_response_with_tool_calls_and_no_user_prompt():
    """Test that an agent run with message_history ending on ModelResponse starts with CallToolsNode."""

    def simple_response(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='Final response')])

    agent = Agent(FunctionModel(simple_response))

    @agent.tool_plain
    def test_tool() -> str:
        return 'Test response'

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[ToolCallPart(tool_name='test_tool', args='{}', tool_call_id='call_123')]),
    ]

    result = agent.run_sync(message_history=message_history)

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='test_tool', args='{}', tool_call_id='call_123')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='test_tool',
                        content='Test response',
                        tool_call_id='call_123',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Final response')],
                usage=RequestUsage(input_tokens=53, output_tokens=4),
                model_name='function:simple_response:',
                model_id='function:function:simple_response:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[-2:]


def test_run_with_history_ending_on_model_response_with_tool_calls_no_user_prompt_and_instructions():
    """Instructions don't make a promptless run skip the history's pending tool calls: they run first."""

    def simple_response(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='Final response')])

    agent = Agent(FunctionModel(simple_response), instructions='Be helpful.')

    @agent.tool_plain
    def test_tool() -> str:
        return 'Test response'

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[ToolCallPart(tool_name='test_tool', args='{}', tool_call_id='call_123')]),
    ]

    result = agent.run_sync(message_history=message_history)

    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='test_tool', content='Test response', tool_call_id='call_123', timestamp=IsDatetime()
                    )
                ],
                timestamp=IsNow(tz=UTC),
                instructions='Be helpful.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Final response')],
                usage=RequestUsage(input_tokens=53, output_tokens=4),
                model_name='function:simple_response:',
                model_id='function:function:simple_response:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_run_with_history_ending_on_model_response_with_tool_calls_and_user_prompt():
    """Test that an agent run raises error when message_history ends on ModelResponse with tool calls and there's a new prompt."""

    def simple_response(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='Final response')])  # pragma: no cover

    agent = Agent(FunctionModel(simple_response))

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[ToolCallPart(tool_name='test_tool', args='{}', tool_call_id='call_123')]),
    ]

    with pytest.raises(
        UserError,
        match=re.escape('Cannot provide a new user prompt when the message history contains unprocessed tool calls.'),
    ):
        agent.run_sync(user_prompt='New question', message_history=message_history)


def test_run_with_history_ending_on_model_response_without_tool_calls_or_user_prompt():
    def simple_response(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='Final response')])  # pragma: no cover

    agent = Agent(FunctionModel(simple_response))

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[TextPart('world')]),
    ]

    result = agent.run_sync(message_history=message_history)
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content='world')],
                timestamp=IsDatetime(),
            ),
        ]
    )

    assert result.new_messages() == snapshot([])


async def test_message_history_ending_on_model_response_with_instructions():
    model = TestModel(custom_output_text='James likes cars in general, especially the Fiat 126p that his parents had.')
    summarize_agent = Agent(
        model,
        instructions="""
        Summarize this conversation to include all important facts about the user and
        what their interactions were about.
        """,
    )

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='Hi, my name is James')]),
        ModelResponse(parts=[TextPart(content='Nice to meet you, James.')]),
        ModelRequest(parts=[UserPromptPart(content='I like cars')]),
        ModelResponse(parts=[TextPart(content='I like them too. Sport cars?')]),
        ModelRequest(parts=[UserPromptPart(content='No, cars in general.')]),
        ModelResponse(parts=[TextPart(content='Awesome. Which one do you like most?')]),
        ModelRequest(parts=[UserPromptPart(content='Fiat 126p')]),
        ModelResponse(parts=[TextPart(content="That's an old one, isn't it?")]),
        ModelRequest(parts=[UserPromptPart(content='Yes, it is. My parents had one.')]),
        ModelResponse(parts=[TextPart(content='Cool. Was it fast?')]),
    ]

    result = await summarize_agent.run(message_history=message_history)

    assert result.output == snapshot('James likes cars in general, especially the Fiat 126p that his parents had.')
    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[],
                timestamp=IsNow(tz=UTC),
                instructions="""\
Summarize this conversation to include all important facts about the user and
        what their interactions were about.\
""",
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='James likes cars in general, especially the Fiat 126p that his parents had.')],
                usage=RequestUsage(input_tokens=73, output_tokens=43),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_empty_response():
    def llm(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[])
        else:
            return ModelResponse(parts=[TextPart('ok here is text')])

    agent = Agent(FunctionModel(llm))

    result = agent.run_sync('Hello')

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=51),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please return text.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='ok here is text')],
                usage=RequestUsage(input_tokens=55, output_tokens=4),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_empty_response_exceeds_max_retries():
    def llm(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[])

    agent = Agent(FunctionModel(llm), output_type=tuple[str, int])

    with capture_run_messages() as messages:
        with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(1\)'):
            agent.run_sync('Hello')

    assert messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=51),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please return text or include your response in a tool call.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=63),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_agent_message_history_includes_run_id() -> None:
    agent = Agent(TestModel(custom_output_text='testing run_id'))

    result = agent.run_sync('Hello')
    history = result.all_messages()

    run_ids = [message.run_id for message in history]
    assert run_ids == snapshot([IsStr(), IsStr()])
    assert len({*run_ids}) == snapshot(1)


def test_agent_message_history_includes_conversation_id() -> None:
    agent = Agent(TestModel(custom_output_text='testing conv_id'))

    result = agent.run_sync('Hello')

    assert result.conversation_id != result.run_id
    conversation_ids = [message.conversation_id for message in result.all_messages()]
    assert conversation_ids == [result.conversation_id, result.conversation_id]


def test_agent_conversation_id_resolves_from_message_history() -> None:
    agent = Agent(TestModel(custom_output_text='continuation'))

    first = agent.run_sync('first turn')
    second = agent.run_sync('second turn', message_history=first.all_messages())

    assert second.conversation_id == first.conversation_id
    new_conv_ids = [m.conversation_id for m in second.new_messages()]
    assert all(cid == first.conversation_id for cid in new_conv_ids)


def test_agent_conversation_id_explicit_override() -> None:
    agent = Agent(TestModel(custom_output_text='explicit'))

    result = agent.run_sync('hi', conversation_id='conv-app-42')
    assert result.conversation_id == 'conv-app-42'
    assert all(m.conversation_id == 'conv-app-42' for m in result.all_messages())


def test_agent_conversation_id_new_sentinel_forks() -> None:
    agent = Agent(TestModel(custom_output_text='fork'))

    first = agent.run_sync('first')
    forked = agent.run_sync('branch', message_history=first.all_messages(), conversation_id='new')

    assert forked.conversation_id != first.conversation_id
    new_conv_ids = [m.conversation_id for m in forked.new_messages()]
    assert all(cid == forked.conversation_id for cid in new_conv_ids)


def test_agent_conversation_id_available_in_run_context() -> None:
    captured: list[str | None] = []

    def capture_metadata(ctx: RunContext) -> dict[str, Any]:
        captured.append(ctx.conversation_id)
        return {}

    agent = Agent(TestModel(custom_output_text='ctx'), metadata=capture_metadata)
    result = agent.run_sync('hi', conversation_id='conv-from-ctx')

    assert result.conversation_id == 'conv-from-ctx'
    assert captured
    assert all(cid == 'conv-from-ctx' for cid in captured)


async def test_agent_conversation_id_surfaces_on_iter_and_async_stream() -> None:
    """`conversation_id` is reachable from `AgentRun` and `StreamedRunResult`."""
    agent = Agent(TestModel(custom_output_text='surfaced'))

    async with agent.iter('hi', conversation_id='conv-iter') as agent_run:
        assert agent_run.conversation_id == 'conv-iter'
        async for _ in agent_run:
            pass

    async with agent.run_stream('hi', conversation_id='conv-async-stream') as stream:
        assert stream.conversation_id == 'conv-async-stream'
        await stream.get_output()


def test_agent_conversation_id_surfaces_on_sync_stream() -> None:
    """`conversation_id` is reachable from `StreamedRunResultSync`."""
    agent = Agent(TestModel(custom_output_text='surfaced'))
    with agent.run_stream_sync('hi', conversation_id='conv-sync-stream') as result:
        assert result.conversation_id == 'conv-sync-stream'


async def test_agent_run_result_conversation_id_property() -> None:
    """`AgentRunResult.conversation_id` returns the run's conversation ID."""
    agent = Agent(TestModel(custom_output_text='ok'))
    result = await agent.run('hi', conversation_id='conv-result')
    assert result.conversation_id == 'conv-result'


def test_agent_run_id_explicit_override() -> None:
    agent = Agent(TestModel(custom_output_text='explicit'))

    result = agent.run_sync('hi', run_id='run-app-42')
    assert result.run_id == 'run-app-42'
    assert all(m.run_id == 'run-app-42' for m in result.all_messages())


def test_agent_run_id_not_inherited_from_message_history() -> None:
    agent = Agent(TestModel(custom_output_text='continuation'))

    first = agent.run_sync('first turn', run_id='run-first')
    second = agent.run_sync('second turn', message_history=first.all_messages())

    assert second.run_id != first.run_id
    assert all(m.run_id == second.run_id for m in second.new_messages())


def test_agent_run_id_available_in_run_context() -> None:
    captured: list[str | None] = []

    def capture_metadata(ctx: RunContext) -> dict[str, Any]:
        captured.append(ctx.run_id)
        return {}

    agent = Agent(TestModel(custom_output_text='ctx'), metadata=capture_metadata)
    result = agent.run_sync('hi', run_id='run-from-ctx')

    assert result.run_id == 'run-from-ctx'
    assert captured
    assert all(rid == 'run-from-ctx' for rid in captured)


async def test_agent_run_id_surfaces_on_iter_and_async_stream() -> None:
    """`run_id` is reachable from `AgentRun` and `StreamedRunResult`."""
    agent = Agent(TestModel(custom_output_text='surfaced'))

    async with agent.iter('hi', run_id='run-iter') as agent_run:
        assert agent_run.run_id == 'run-iter'
        async for _ in agent_run:
            pass

    async with agent.run_stream('hi', run_id='run-async-stream') as stream:
        assert stream.run_id == 'run-async-stream'
        await stream.get_output()


async def test_after_model_request_fresh_response_stamps_call_tools_node() -> None:
    """`CallToolsNode.model_response` must be the stamped history object after a hook rewrite."""

    @dataclass
    class RewriteResponseCap(AbstractCapability):
        async def after_model_request(
            self,
            ctx: RunContext,
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart(content='rewritten')])

    def llm(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='from model')])

    agent = Agent(FunctionModel(llm), capabilities=[RewriteResponseCap()])
    saw_call_tools = False
    async with agent.iter('hi', run_id='run-hook') as agent_run:
        async for node in agent_run:
            if Agent.is_call_tools_node(node):
                saw_call_tools = True
                assert node.model_response.run_id == 'run-hook'
                assert node.model_response is agent_run.ctx.state.message_history[-1]
                part = node.model_response.parts[0]
                assert isinstance(part, TextPart)
                assert part.content == 'rewritten'

    assert saw_call_tools
    assert agent_run.result is not None
    assert agent_run.result.output == 'rewritten'


def test_agent_run_id_surfaces_on_sync_stream() -> None:
    """`run_id` is reachable from `StreamedRunResultSync`."""
    agent = Agent(TestModel(custom_output_text='surfaced'))
    with agent.run_stream_sync('hi', run_id='run-sync-stream') as result:
        assert result.run_id == 'run-sync-stream'


async def test_agent_run_result_run_id_property() -> None:
    """`AgentRunResult.run_id` returns the run's ID."""
    agent = Agent(TestModel(custom_output_text='ok'))
    result = await agent.run('hi', run_id='run-result')
    assert result.run_id == 'run-result'


async def test_agent_run_id_fresh_on_deferred_resume() -> None:
    """Deferred-tool resume is a new agent run — it gets a fresh `run_id`, not the paused run's."""

    def llm(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='needs_approval', args={}, tool_call_id='approve-me')])
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool_plain(requires_approval=True)
    def needs_approval() -> str:
        return 'approved'

    paused = await agent.run('go', run_id='run-hitl-1')
    assert isinstance(paused.output, DeferredToolRequests)
    assert paused.run_id == 'run-hitl-1'

    resumed = await agent.run(
        message_history=paused.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'approve-me': True}),
    )
    assert resumed.run_id != paused.run_id
    assert all(m.run_id == resumed.run_id for m in resumed.new_messages())
    # History from the paused run keeps its original stamps.
    assert all(m.run_id == 'run-hitl-1' for m in resumed.all_messages()[: len(paused.all_messages())])


def test_agent_run_id_reuse_in_message_history_raises() -> None:
    agent = Agent(TestModel(custom_output_text='ok'))

    first = agent.run_sync('first', run_id='run-reuse-me')
    with pytest.raises(UserError, match=r"`run_id='run-reuse-me'` already appears in `message_history`"):
        agent.run_sync('second', message_history=first.all_messages(), run_id='run-reuse-me')


def test_agent_run_id_empty_string_raises() -> None:
    agent = Agent(TestModel(custom_output_text='ok'))
    with pytest.raises(UserError, match=r'`run_id` must be a non-empty string'):
        agent.run_sync('hi', run_id='')


async def test_agent_run_id_stamped_on_request_before_hooks() -> None:
    """The pending request already carries `run_id` when `before_model_request` hooks see it.

    The request is stamped again after hooks, so this pre-hook stamp is only observable
    from inside a hook. Not a VCR test: in-memory framework behavior.
    """
    seen: list[str | None] = []

    async def capture(ctx: RunContext[Any], request_context: ModelRequestContext) -> ModelRequestContext:
        seen.append(request_context.messages[-1].run_id)
        return request_context

    agent = Agent(TestModel(custom_output_text='ok'), capabilities=[Hooks(before_model_request=capture)])
    await agent.run('hi', run_id='run-pre-hook')
    # A trailing request from `message_history`, as UI adapters send it, is stamped before hooks too.
    result = await agent.run(message_history=[ModelRequest(parts=[UserPromptPart('hi')])], run_id='run-from-history')
    # It is still prior context, not a new message.
    assert [type(message) for message in result.new_messages()] == [ModelResponse]
    # One that already has a `run_id` keeps it.
    await agent.run(message_history=[ModelRequest(parts=[UserPromptPart('hi')], run_id='run-earlier')])

    assert seen == ['run-pre-hook', 'run-from-history', 'run-earlier']


def test_agent_run_id_duplicate_on_model_response_raises() -> None:
    """The duplicate check scans responses too, not just requests.

    Not a VCR test: the guard raises before any model request is made.
    """
    agent = Agent(TestModel(custom_output_text='ok'))
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='prior')]),
        ModelResponse(parts=[TextPart(content='prior answer')], run_id='run-dup'),
    ]
    with pytest.raises(UserError, match=r"`run_id='run-dup'` already appears in `message_history`"):
        agent.run_sync('hi', message_history=history, run_id='run-dup')


async def test_agent_run_id_on_run_stream_events() -> None:
    """`run_id=` flows through `run_stream_events` to the run result and message stamps.

    Not a VCR test: id stamping is in-memory framework behavior that a cassette match
    would not protect.
    """
    agent = Agent(TestModel(custom_output_text='streamed'))
    async with agent.run_stream_events('hi', run_id='run-events') as events:
        collected = [event async for event in events]

    result_event = collected[-1]
    assert isinstance(result_event, AgentRunResultEvent)
    assert result_event.result.run_id == 'run-events'
    messages = result_event.result.all_messages()
    assert len(messages) == 2
    assert all(m.run_id == 'run-events' for m in messages)


def test_agent_preserves_model_response_run_id() -> None:
    """Model responses that already carry a `run_id` (e.g. Prefect cache hits) keep it.

    Soft-fill via `fill_run_metadata`: a pre-set producer `run_id` is preserved on the
    shared object and in history (same policy as main / #6313).
    """
    cached = ModelResponse(parts=[TextPart(content='ok')], run_id='stale-from-cache')

    def llm(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return cached

    agent = Agent(FunctionModel(llm))
    result = agent.run_sync('hi', run_id='run-current')

    assert result.run_id == 'run-current'
    responses = [m for m in result.all_messages() if isinstance(m, ModelResponse)]
    assert responses
    assert all(m.run_id == 'stale-from-cache' for m in responses)
    assert cached.run_id == 'stale-from-cache'


def test_agent_fill_run_metadata_mutates_unstamped_response_singleton() -> None:
    """In-place soft-fill stamps unset fields onto a reused ModelResponse singleton.

    Matches main: models that return the same unstamped object across runs will see
    the first run's `run_id` stick on later runs. Prefect avoids this by stamping
    before cache persist (`_stamp_response_provenance`).
    """
    cached = ModelResponse(parts=[TextPart(content='ok')])

    def llm(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return cached

    agent = Agent(FunctionModel(llm))
    first = agent.run_sync('hi', run_id='run-a')
    second = agent.run_sync('hi', run_id='run-b')

    assert first.run_id == 'run-a'
    assert second.run_id == 'run-b'
    assert cached.run_id == 'run-a'
    assert cached is second.all_messages()[-1]
    assert second.all_messages()[-1].run_id == 'run-a'


async def test_agent_run_result_metadata_available() -> None:
    agent = Agent(
        TestModel(custom_output_text='metadata output'),
        metadata=lambda ctx: {'prompt': ctx.prompt},
    )

    result = await agent.run('metadata prompt')
    assert result.output == 'metadata output'
    assert result.metadata == {'prompt': 'metadata prompt'}


async def test_agent_iter_metadata_surfaces_on_result() -> None:
    agent = Agent(TestModel(custom_output_text='iter metadata output'), metadata={'env': 'tests'})

    async with agent.iter('iter metadata prompt') as agent_run:
        async for _ in agent_run:
            pass

    assert agent_run.metadata == {'env': 'tests'}
    assert agent_run.result is not None
    assert agent_run.result.metadata == {'env': 'tests'}


async def test_agent_iter_prepares_all_run_inputs() -> None:
    selected_steps: list[int] = []
    seen_tools: list[list[str]] = []
    output_retries: list[int] = []

    def output(ctx: RunContext[object], result: str) -> str:
        assert ctx.max_retries == 1
        output_retries.append(ctx.retry)
        if ctx.retry == 0:
            raise ModelRetry('retry once')
        return result

    run_toolset = FunctionToolset()

    @run_toolset.tool_plain
    def run_tool() -> str:
        return 'from run toolset'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_tools.append([tool.name for tool in info.function_tools])
        has_run_tool_return = any(
            isinstance(part, ToolReturnPart) and part.tool_name == 'run_tool'
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        if not has_run_tool_return:
            return ModelResponse(parts=[ToolCallPart('run_tool', {})])

        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'result': 'done'})])

    selected_model = FunctionModel(respond)

    def select(ctx: ModelSelectionContext[object]) -> Model:
        selected_steps.append(ctx.run_step)
        return selected_model

    agent = Agent(
        None,
        metadata={'agent': 'metadata'},
        output_type=ToolOutput(output),
        retries={'output': 3},
    )

    async with agent.iter(
        'hi',
        spec=AgentSpec(metadata={'spec': 'metadata'}, retries={'output': 0}),
        capabilities=[SelectModel(select)],
        toolsets=[run_toolset],
        metadata={'run': 'metadata'},
        retries={'output': 1},
    ) as agent_run:
        assert agent_run.metadata == {'agent': 'metadata', 'spec': 'metadata', 'run': 'metadata'}
        async for _ in agent_run:
            pass

    assert agent_run.result is not None
    assert agent_run.result.output == 'done'
    assert agent_run.result.metadata == {'agent': 'metadata', 'spec': 'metadata', 'run': 'metadata'}
    assert selected_steps == [1, 2, 3]
    assert seen_tools == [['run_tool'], ['run_tool'], ['run_tool']]
    assert output_retries == [0, 1]


async def test_agent_metadata_persisted_when_run_fails() -> None:
    agent = Agent(
        TestModel(),
        metadata=lambda ctx: {'prompt': ctx.prompt},
    )

    @agent.tool
    def explode(_: RunContext) -> str:
        raise RuntimeError('explode')

    failing_prompt = 'metadata failure prompt'
    captured_run = None

    with pytest.raises(RuntimeError, match='explode'):
        async with agent.iter(failing_prompt) as agent_run:
            captured_run = agent_run
            async for _ in agent_run:
                pass

    assert captured_run is not None
    assert captured_run.metadata == {'prompt': failing_prompt}
    assert captured_run.result is None


async def test_agent_metadata_recomputed_on_successful_run() -> None:
    agent = Agent(
        TestModel(custom_output_text='recomputed metadata'),
        metadata=lambda ctx: {'requests': ctx.usage.requests},
    )

    async with agent.iter('recompute metadata prompt') as agent_run:
        initial_metadata = agent_run.metadata
        async for _ in agent_run:
            pass

    assert initial_metadata == {'requests': 0}
    assert agent_run.metadata == {'requests': 1}
    assert agent_run.result is not None
    assert agent_run.result.metadata == {'requests': 1}


async def test_agent_metadata_override_with_dict() -> None:
    agent = Agent(TestModel(custom_output_text='override dict base'), metadata={'env': 'base'})

    with agent.override(metadata={'env': 'override'}):
        result = await agent.run('override dict prompt')

    assert result.metadata == {'env': 'override'}


async def test_agent_metadata_override_with_callable() -> None:
    agent = Agent(TestModel(custom_output_text='override callable base'), metadata={'env': 'base'})

    with agent.override(metadata=lambda ctx: {'computed': ctx.prompt}):
        result = await agent.run('callable override prompt')

    assert result.metadata == {'computed': 'callable override prompt'}


async def test_agent_run_metadata_kwarg_dict() -> None:
    agent = Agent(TestModel(custom_output_text='kwarg dict output'))

    result = await agent.run('kwarg dict prompt', metadata={'env': 'run'})

    assert result.metadata == {'env': 'run'}


async def test_agent_run_metadata_kwarg_callable() -> None:
    agent = Agent(TestModel(custom_output_text='kwarg callable output'))

    def run_meta(ctx: RunContext) -> dict[str, Any]:
        return {'prompt': ctx.prompt}

    result = await agent.run('kwarg callable prompt', metadata=run_meta)

    assert result.metadata == {'prompt': 'kwarg callable prompt'}


async def test_agent_run_metadata_kwarg_merges_agent_metadata() -> None:
    agent = Agent(TestModel(custom_output_text='kwarg merge output'), metadata={'env': 'base', 'shared': 'agent'})

    result = await agent.run('kwarg merge prompt', metadata={'run': 'value', 'shared': 'run'})

    assert result.metadata == {'env': 'base', 'run': 'value', 'shared': 'run'}


async def test_agent_run_metadata_kwarg_ignored_with_override() -> None:
    agent = Agent(TestModel(custom_output_text='kwarg override output'), metadata={'env': 'base'})

    with agent.override(metadata={'env': 'override', 'override_only': True}):
        result = await agent.run('kwarg override prompt', metadata={'run_only': True})

    assert result.metadata == {'env': 'override', 'override_only': True}


@dataclass
class AgentMetadataCompatibilityCase:
    name: str
    base: dict[str, object] | None
    run: dict[str, object] | None
    expected: dict[str, object] | None
    identity: Literal['base', 'run', 'new', 'none']


@pytest.mark.parametrize(
    'case',
    [
        AgentMetadataCompatibilityCase('no metadata', None, None, None, 'none'),
        AgentMetadataCompatibilityCase('empty base', {}, None, {}, 'base'),
        AgentMetadataCompatibilityCase('empty run', None, {}, None, 'none'),
        AgentMetadataCompatibilityCase('truthy base and empty run', {'base': True}, {}, {'base': True}, 'base'),
        AgentMetadataCompatibilityCase('truthy run only', None, {'run': True}, {'run': True}, 'run'),
        AgentMetadataCompatibilityCase(
            'two truthy dicts',
            {'shared': 'base', 'base': True},
            {'shared': 'run', 'run': True},
            {'shared': 'run', 'base': True, 'run': True},
            'new',
        ),
    ],
    ids=lambda case: case.name,
)
async def test_agent_metadata_resolution(case: AgentMetadataCompatibilityCase) -> None:
    agent = Agent(TestModel(), metadata=case.base)

    result = await agent.run('hello', metadata=case.run)

    assert result.metadata == case.expected
    if case.identity == 'base':
        assert result.metadata is case.base
    elif case.identity == 'run':
        assert result.metadata is case.run
    elif case.identity == 'new':
        assert result.metadata is not case.base
        assert result.metadata is not case.run
    else:
        assert result.metadata is None


async def test_agent_metadata_factories_resolve_in_order_and_override_skips_them() -> None:
    calls: list[str] = []
    spec_metadata: dict[str, object] = {'shared': 'spec', 'spec': True}

    def base_factory(_ctx: RunContext[object]) -> dict[str, object]:
        calls.append('base')
        return {'shared': 'base', 'base': True}

    def run_factory(_ctx: RunContext[object]) -> dict[str, object]:
        calls.append('run')
        return {'shared': 'run', 'run': True}

    agent = Agent(TestModel(), metadata=base_factory)
    result = await agent.run('hello', spec=AgentSpec(metadata=spec_metadata), metadata=run_factory)

    assert calls[:2] == ['base', 'run']
    assert result.metadata == {'shared': 'run', 'spec': True, 'base': True, 'run': True}

    calls.clear()
    override: dict[str, object] = {}
    with agent.override(metadata=override):
        result = await agent.run('hello', spec=AgentSpec(metadata=spec_metadata), metadata=run_factory)

    assert result.metadata is override
    assert calls == []


@pytest.mark.parametrize('legacy', [False, True])
async def test_default_run_id_does_not_add_history_traversals(legacy: bool) -> None:
    class CountingHistory(list[ModelMessage]):
        iterations: int = 0

        def __iter__(self) -> Iterator[ModelMessage]:
            self.iterations += 1
            return super().__iter__()

    class LegacyCapability(AbstractCapability[object]):
        def get_default_run_id(self) -> str:
            return 'legacy-run-id'

    capabilities: list[AbstractCapability[object]] = [LegacyCapability()] if legacy else []
    agent = Agent(TestModel(), capabilities=capabilities)
    history = CountingHistory(
        [
            ModelRequest(parts=[UserPromptPart('previous question')], run_id='previous-run'),
            ModelResponse(parts=[TextPart('previous answer')], run_id='previous-run'),
        ]
    )
    await agent.run('hello', message_history=history)
    # Legacy IDs need a collision scan; keep each path within its established traversal budget.
    assert history.iterations <= (4 if legacy else 3)


def test_unknown_tool():
    def empty(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('foobar', '{}')])

    agent = Agent(FunctionModel(empty))

    with capture_run_messages() as messages:
        with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'foobar' exceeded max retries count of 1"):
            agent.run_sync('Hello')
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foobar',
                        content="Unknown tool name: 'foobar'. No tools available.",
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='unknown_tool', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=61, output_tokens=4),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )


def test_failed_run_history_is_resumable():
    """A history captured from a run that raised is resumable, not just one from a cancelled run.

    The run ends on a response whose tool call never got a result, and the interrupted request
    that closes out the turn is empty because nothing completed. It's still recorded, so the
    dangling call is closed out with a synthesized return and the history takes a new prompt.
    """
    seen_by_model: list[list[ModelMessage]] = []

    def model_func(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        seen_by_model.append(list(messages))
        if any(isinstance(part, UserPromptPart) and part.content == 'Never mind.' for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart('success')])
        return ModelResponse(parts=[ToolCallPart('foobar', '{}', tool_call_id='call_foobar')])

    agent = Agent(FunctionModel(model_func))

    with capture_run_messages() as messages:
        with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'foobar' exceeded max retries count of 1"):
            agent.run_sync('Hello')

    response = messages[-2]
    assert isinstance(response, ModelResponse)

    result = agent.run_sync('Never mind.', message_history=messages)
    assert result.output == 'success'
    assert seen_by_model[-1][-1] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='foobar',
                    content='The tool call was interrupted before a result was produced.',
                    tool_call_id='call_foobar',
                    metadata={'pydantic_ai_synthesized_tool_return': True},
                    timestamp=response.timestamp,
                    outcome='interrupted',
                ),
                UserPromptPart(content='Never mind.', timestamp=IsNow(tz=UTC)),
            ],
            timestamp=IsNow(tz=UTC),
        )
    )


def test_unknown_tool_fix():
    def empty(m: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if len(m) > 1:
            return ModelResponse(parts=[TextPart('success')])
        else:
            return ModelResponse(parts=[ToolCallPart('foobar', '{}')])

    agent = Agent(FunctionModel(empty))

    result = agent.run_sync('Hello')
    assert result.output == 'success'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foobar',
                        content="Unknown tool name: 'foobar'. No tools available.",
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='unknown_tool', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success')],
                usage=RequestUsage(input_tokens=61, output_tokens=3),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_unknown_tool_multiple_retries():
    num_retries = 2

    def empty(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('foobar', '{}')])

    agent = Agent(FunctionModel(empty), retries={'tools': num_retries, 'output': num_retries})

    with capture_run_messages() as messages:
        with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'foobar' exceeded max retries count of 2"):
            agent.run_sync('Hello')
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foobar',
                        content="Unknown tool name: 'foobar'. No tools available.",
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='unknown_tool', attempt=1, max_retries=2),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=61, output_tokens=4),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foobar',
                        content="Unknown tool name: 'foobar'. No tools available.",
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                        outcome='retried',
                        retry=RetryInfo(cause='unknown_tool', attempt=2, max_retries=2),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args='{}', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=71, output_tokens=6),
                model_name='function:empty:',
                model_id='function:function:empty:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )


def test_unknown_tool_per_tool_retries_exceeded():
    """When output_retries > retries, the per-tool retry limit fires before the agent-level one."""

    def empty(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('foobar', '{}')])

    agent = Agent(FunctionModel(empty), retries={'tools': 1, 'output': 5})

    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'foobar' exceeded max retries count of 1"):
        agent.run_sync('Hello')


@pytest.mark.parametrize(
    ('call', 'max_retries', 'last_cause'),
    [
        pytest.param(ToolCallPart('flaky', {'x': 1}), 2, 'model_retry', id='model_retry'),
        pytest.param(ToolCallPart('flaky', {'x': 'one'}), 2, 'validation_error', id='validation_error'),
        pytest.param(ToolCallPart('made_up', {}), 1, 'unknown_tool', id='unknown_tool'),
    ],
)
def test_tool_retries_exceeded(call: ToolCallPart, max_retries: int, last_cause: str):
    """A tool that runs out of retries raises `ToolRetriesExceeded`, naming the tool, the limit and the last cause.

    A scripted `FunctionModel` repeats the same call until the limit, which no recorded provider can be made to do on
    demand, so this is a unit test, not a VCR test.
    """

    def call_tool(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[call])

    agent = Agent(FunctionModel(call_tool))

    @agent.tool_plain(retries=2)
    def flaky(x: int) -> str:
        raise ModelRetry('try again')

    with pytest.raises(ToolRetriesExceeded) as exc_info:
        agent.run_sync('Hello')

    error = exc_info.value
    assert isinstance(error, UnexpectedModelBehavior)
    assert error.message == (
        f'Tool {call.tool_name!r} exceeded max retries count of {max_retries}. Consider raising the retry limit, '
        'or see the docs on tool retries: https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/#tool-retries'
    )
    assert (error.tool_name, error.max_retries, error.last_cause) == (call.tool_name, max_retries, last_cause)


def _reject_output(value: str) -> str:
    raise ModelRetry('try again')


@pytest.mark.parametrize(
    ('output_type', 'part', 'tool_name', 'last_cause'),
    [
        pytest.param(
            Foo,
            ToolCallPart('final_result', {'a': 'x'}),
            'final_result',
            'validation_error',
            id='tool-validation_error',
        ),
        pytest.param(
            _reject_output,
            ToolCallPart('final_result', {'value': 'x'}),
            'final_result',
            'model_retry',
            id='tool-model_retry',
        ),
        pytest.param(NativeOutput(Foo), TextPart('not json'), None, 'validation_error', id='text-validation_error'),
        pytest.param(TextOutput(_reject_output), TextPart('x'), None, 'model_retry', id='text-model_retry'),
        pytest.param(str, TextPart('x'), None, 'model_retry', id='text-output_validator'),
        pytest.param(Foo, ThinkingPart('hmm'), None, 'no_output', id='no_output'),
    ],
)
def test_output_retries_exceeded(
    output_type: OutputSpec[Foo | str], part: ModelResponsePart, tool_name: str | None, last_cause: str
):
    """Output that runs out of retries raises `OutputRetriesExceeded`, for an output tool call and for text alike.

    A scripted `FunctionModel` sends the same rejected output until the limit, which no recorded provider can be made
    to do on demand, so this is a unit test, not a VCR test.
    """

    def respond(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[part])

    if output_type is str:
        text_agent = Agent(FunctionModel(respond), output_type=str)

        @text_agent.output_validator
        def reject_text(value: str) -> str:
            raise ModelRetry('try again')

        run = text_agent.run_sync
    else:
        run = Agent(FunctionModel(respond), output_type=output_type).run_sync

    with pytest.raises(OutputRetriesExceeded) as exc_info:
        run('Hello')

    error = exc_info.value
    assert isinstance(error, UnexpectedModelBehavior)
    assert not isinstance(error, ToolRetriesExceeded)
    assert error.message == 'Exceeded maximum output retries (1)'
    assert (error.tool_name, error.max_retries, error.last_cause) == (tool_name, 1, last_cause)


def test_output_retries_exceeded_reports_the_output_tools_own_limit():
    """An output tool with its own `max_retries` is what `OutputRetriesExceeded` reports, not the agent's budget.

    A scripted `FunctionModel` sends the same invalid output until the limit, which no recorded provider can be made
    to do on demand, so this is a unit test, not a VCR test.
    """

    def respond(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('final_result', {'a': 'x'})])

    agent = Agent(FunctionModel(respond), output_type=ToolOutput(Foo, max_retries=3), retries={'output': 1})

    with pytest.raises(OutputRetriesExceeded) as exc_info:
        agent.run_sync('Hello')

    assert exc_info.value.max_retries == 3
    assert exc_info.value.message == 'Exceeded maximum output retries (3)'


def _output_tool_agent_raising_from_hook(error: Exception) -> Agent[None, Foo]:
    def respond(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('final_result', {'a': 1, 'b': 'x'})])

    class RaisingCapability(AbstractCapability[Any]):
        async def before_output_process(
            self, ctx: RunContext[Any], *, output_context: OutputContext, output: Any
        ) -> Any:
            raise error

    return Agent(FunctionModel(respond), output_type=Foo, capabilities=[RaisingCapability()])


def test_output_retries_exceeded_cause_from_hook_retry():
    """A retry an output hook raises ready-made has no underlying error, so its own part says why it was needed.

    The retry only comes from a hook raising it, not from anything a provider sends, so this is a unit test, not a VCR
    test.
    """
    retry = ToolReturnPart(
        tool_name='final_result', content='no', outcome='retried', retry=RetryInfo(cause='validation_error')
    )
    agent = _output_tool_agent_raising_from_hook(ToolRetryError(retry))

    with pytest.raises(OutputRetriesExceeded) as exc_info:
        agent.run_sync('Hello')

    error = exc_info.value
    assert (error.tool_name, error.max_retries, error.last_cause) == ('final_result', 1, 'validation_error')


def test_output_hook_unexpected_model_behavior_is_not_retries_exceeded():
    """An `UnexpectedModelBehavior` an output hook raises isn't a retry limit, so it doesn't become `OutputRetriesExceeded`.

    The error only comes from a hook raising it, not from anything a provider sends, so this is a unit test, not a VCR
    test.
    """
    agent = _output_tool_agent_raising_from_hook(UnexpectedModelBehavior('boom'))

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(1\)') as exc_info:
        agent.run_sync('Hello')

    assert type(exc_info.value) is UnexpectedModelBehavior


@pytest.mark.parametrize('external', [pytest.param(True, id='external'), pytest.param(False, id='requires_approval')])
def test_deferred_tool_cutoff_raises_incomplete_tool_call(external: bool):
    """A deferred tool call cut off by the token limit raises `IncompleteToolCall`, as a function tool call does.

    `FunctionModel` scripts the cut-off response: what's under test is how the agent graph handles it,
    not how a provider reports a `'length'` finish reason.
    """
    requests = 0

    def model_function(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        return ModelResponse(
            parts=[ToolCallPart(tool_name='deferred_tool', args='{"value":', tool_call_id='call-1')],
            finish_reason='length',
        )

    toolset: AbstractToolset[object]
    if external:
        toolset = ExternalToolset(
            [
                ToolDefinition(
                    name='deferred_tool',
                    parameters_json_schema={
                        'type': 'object',
                        'properties': {'value': {'type': 'string'}},
                        'required': ['value'],
                    },
                )
            ]
        )
    else:
        toolset = FunctionToolset()

        @toolset.tool_plain(requires_approval=True)
        def deferred_tool(value: str) -> str:
            assert False

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests], toolsets=[toolset])

    with pytest.raises(IncompleteToolCall) as exc_info:
        agent.run_sync('test')

    assert str(exc_info.value) == (
        'Model token limit (provider default) exceeded while generating a tool call, '
        'resulting in incomplete arguments. Increase the `max_tokens` model setting, or simplify the prompt '
        'to result in a shorter response that will fit within the limit.'
    )
    # Neither is retried: re-prompting the model with the same token limit would only cut the arguments off again.
    assert requests == 1


def test_tool_exceeds_token_limit_error():
    def return_incomplete_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        resp = ModelResponse(parts=[ToolCallPart('dummy_tool', args='{"foo": "bar",')])
        resp.finish_reason = 'length'
        return resp

    agent = Agent(FunctionModel(return_incomplete_tool), output_type=str)

    with pytest.raises(
        IncompleteToolCall,
        match=r'Model token limit \(10\) exceeded while generating a tool call, resulting in incomplete arguments\.',
    ) as exc_info:
        agent.run_sync('Hello', model_settings=ModelSettings(max_tokens=10))
    assert isinstance(exc_info.value, OutputTokenLimitExceeded)
    assert not isinstance(exc_info.value, (ToolRetriesExceeded, OutputRetriesExceeded))

    with pytest.raises(
        IncompleteToolCall,
        match=r'Model token limit \(provider default\) exceeded while generating a tool call, resulting in incomplete arguments\.',
    ):
        agent.run_sync('Hello')


def test_tool_exceeds_token_limit_with_empty_args():
    """A function tool call with no arguments at the token limit was cut off: Anthropic sends `{}` for one.

    `FunctionModel` scripts the cut-off response: what's under test is how the agent graph handles a function tool
    call like that, while `test_anthropic_tool_output_cut_off_by_max_tokens` records what Anthropic sends.
    """
    requests = 0

    def return_empty_args(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        return ModelResponse(parts=[ToolCallPart('dummy_tool', args={})], finish_reason='length')

    agent = Agent(FunctionModel(return_empty_args), output_type=str)

    @agent.tool_plain
    def dummy_tool(foo: str) -> str:
        return 'tool-ok'  # pragma: no cover

    with pytest.raises(
        IncompleteToolCall,
        match=r'Model token limit \(provider default\) exceeded while generating a tool call, resulting in incomplete arguments\.',
    ):
        agent.run_sync('Hello')
    # Re-prompting with the same token limit would only cut the call off again, as for arguments that don't parse.
    assert requests == 1


def test_tool_exceeds_token_limit_but_complete_args():
    def return_complete_tool_but_hit_limit(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            resp = ModelResponse(parts=[ToolCallPart('dummy_tool', args='{"foo": "bar"}')])
            resp.finish_reason = 'length'
            return resp
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(return_complete_tool_but_hit_limit), output_type=str)

    @agent.tool_plain
    def dummy_tool(foo: str) -> str:
        return 'tool-ok'

    result = agent.run_sync('Hello')
    assert result.output == 'done'


def test_tool_exceeds_token_limit_but_complete_non_object_args():
    """Complete JSON wasn't cut off, so a function tool call whose args aren't an object isn't an `IncompleteToolCall`."""

    def return_non_object_args(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('dummy_tool', args='["bar"]')], finish_reason='length')

    agent = Agent(FunctionModel(return_non_object_args), output_type=str)

    @agent.tool_plain
    def dummy_tool(foo: str) -> str:
        return 'tool-ok'  # pragma: no cover

    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'dummy_tool' exceeded max retries count of 1") as exc_info:
        agent.run_sync('Hello')
    assert not isinstance(exc_info.value, IncompleteToolCall)


def test_function_tool_args_that_parse_but_are_rejected_with_finish_reason_length_are_retried():
    """Only arguments cut off before they're complete are blamed on the token limit: arguments that parse are retried.

    Not a VCR test: no provider can be reliably recorded returning complete but schema-invalid JSON with a `'length'`
    finish reason; `test_openai_responses_function_tool_call_cut_off_by_max_tokens` records the cut-off case.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('get_weather', '{"town": "Paris"}')], finish_reason='length')
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('get_weather', '{"city": "Paris"}')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'sunny'

    result = agent.run_sync('Hello')
    assert result.output == 'done'
    assert [part.outcome for part in result.all_messages()[2].parts if isinstance(part, ToolReturnPart)] == snapshot(
        ['retried']
    )


def test_cut_off_function_tool_call_that_is_not_the_last_part_is_retried():
    """Only the response's last part can have been cut off by the token limit, so an earlier invalid call is retried.

    Not a VCR test: no provider reliably truncates the first of two tool calls while the last part is complete;
    `test_openai_responses_function_tool_call_cut_off_by_max_tokens` records the last-part case.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_weather', '{"city": "Par', tool_call_id='invalid'),
                    ToolCallPart('get_weather', '{"city": "Lyon"}', tool_call_id='valid'),
                ],
                finish_reason='length',
            )
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('get_weather', '{"city": "Paris"}', tool_call_id='retried')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(respond))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f'sunny in {city}'

    result = agent.run_sync('Hello')
    assert result.output == 'done'
    assert [
        (part.tool_call_id, part.outcome) for part in result.all_messages()[2].parts if isinstance(part, ToolReturnPart)
    ] == snapshot([('invalid', 'retried'), ('valid', 'success')])


async def test_streamed_output_is_kept_when_a_later_function_tool_call_is_cut_off():
    """Once `run_stream()` has the output, a function tool call after it that the token limit cut off is only retried.

    The caller already has the output, so there's no re-prompt to save by raising `IncompleteToolCall`.

    Not a VCR test: no provider reliably ends a response at `max_tokens` inside a function tool call that follows a
    complete output tool call, so the stream is scripted; `test_openai_responses_function_tool_call_cut_off_by_max_tokens`
    records a cut-off function tool call on its own.
    """

    async def stream(_: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='{"name": "Paris", "population": 3}')}
        yield {1: DeltaToolCall(name='get_weather', json_args='{"city": "Par')}

    agent = Agent(_LengthFunctionModel(stream_function=stream), output_type=ToolOutput(_City))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'sunny'  # pragma: no cover

    async with agent.run_stream('Hello') as result:
        assert await result.get_output() == _City(name='Paris', population=3)
    assert [
        (part.tool_name, part.outcome) for part in result.all_messages()[-1].parts if isinstance(part, ToolReturnPart)
    ] == snapshot([('final_result', 'success'), ('get_weather', 'retried')])


@pytest.mark.parametrize('end_strategy', ['graceful', 'exhaustive'])
def test_cut_off_function_tool_call_after_a_valid_output_tool_call_is_retried_in_run(
    end_strategy: Literal['graceful', 'exhaustive'],
):
    """In `run()`, a cut-off function tool call after a valid output tool call is retried instead of raising.

    The response has a valid output, so the run doesn't fail on it: the function tool call's retry sets the output aside
    and the model is re-prompted, as for any other invalid arguments. `'exhaustive'` validates function tool calls before
    it runs any output tool, so it only checks the output tool call's arguments then: the output function still runs
    once per response.

    Not a VCR test: no provider reliably ends a response at `max_tokens` inside a function tool call that follows a
    complete output tool call; `test_openai_responses_function_tool_call_cut_off_by_max_tokens` records a cut-off function
    tool call on its own.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(info.output_tools[0].name, '{"name": "Paris", "population": 3}'),
                    ToolCallPart('get_weather', '{"city": "Par'),
                ],
                finish_reason='length',
            )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"name": "Lyon", "population": 2}')])

    output_calls: list[str] = []

    def city(name: str, population: int) -> _City:
        output_calls.append(name)
        return _City(name=name, population=population)

    agent = Agent(FunctionModel(respond), output_type=ToolOutput(city), end_strategy=end_strategy)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'sunny'  # pragma: no cover

    result = agent.run_sync('Hello')
    assert result.output == _City(name='Lyon', population=2)
    assert output_calls == ['Paris', 'Lyon']
    assert [
        (part.tool_name, part.content, part.outcome)
        for part in result.all_messages()[2].parts
        if isinstance(part, ToolReturnPart)
    ] == snapshot(
        [
            (
                'final_result',
                'Output not used as the final result - addressing tool retries from this round first.',
                'success',
            ),
            (
                'get_weather',
                [
                    {
                        'type': 'json_invalid',
                        'loc': [],
                        'msg': 'Invalid JSON: EOF while parsing a string at line 1 column 13',
                        'input': '{"city": "Par',
                    }
                ],
                'retried',
            ),
        ]
    )


@pytest.mark.parametrize('end_strategy', ['graceful', 'exhaustive'])
def test_cut_off_function_tool_call_after_an_invalid_output_tool_call_raises(
    end_strategy: Literal['graceful', 'exhaustive'],
):
    """A cut-off function tool call after an output tool call whose arguments don't validate raises right away.

    With no valid output in the response, re-prompting with the same token limit would only cut the call off again.

    Not a VCR test: no provider reliably ends a response at `max_tokens` inside a function tool call that follows an
    output tool call with invalid arguments; `test_openai_responses_function_tool_call_cut_off_by_max_tokens` records a
    cut-off function tool call on its own.
    """
    requests = 0

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal requests
        requests += 1
        return ModelResponse(
            parts=[
                ToolCallPart(info.output_tools[0].name, {'name': 'Paris'}),
                ToolCallPart('get_weather', '{"city": "Par'),
            ],
            finish_reason='length',
        )

    agent = Agent(FunctionModel(respond), output_type=ToolOutput(_City), end_strategy=end_strategy)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'sunny'  # pragma: no cover

    with pytest.raises(IncompleteToolCall):
        agent.run_sync('Hello')
    assert requests == 1


@pytest.mark.parametrize('end_strategy', ['graceful', 'exhaustive'])
def test_invalid_function_tool_args_not_cut_off_validate_the_output_as_often_as_before(
    end_strategy: Literal['graceful', 'exhaustive'],
):
    """A function tool call with invalid arguments that the token limit didn't cut off validates the output only as before.

    The cut-off check looks for a valid output tool call only once the call is known to be cut off, so the common
    "wrong schema" retry doesn't run the output type's validators an extra time.

    Not a VCR test: counting validator runs needs a validator with a side effect, which a recorded response can't add.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(info.output_tools[0].name, {'name': 'Paris'}),
                    ToolCallPart('get_weather', {'town': 'Paris'}),
                ]
            )
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'name': 'Lyon'})])

    validated: list[str] = []

    class City(BaseModel):
        name: str

        @field_validator('name')
        @classmethod
        def record(cls, name: str) -> str:
            validated.append(name)
            return name

    agent = Agent(FunctionModel(respond), output_type=ToolOutput(City), end_strategy=end_strategy)

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return 'sunny'  # pragma: no cover

    output = agent.run_sync('Hello').output
    assert validated == ['Paris', 'Lyon']
    assert output.name == 'Lyon'


def test_empty_response_with_finish_reason_length():
    def return_empty_response(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        resp = ModelResponse(parts=[])
        resp.finish_reason = 'length'
        return resp

    agent = Agent(FunctionModel(return_empty_response), output_type=str)

    with pytest.raises(
        OutputTokenLimitExceeded,
        match=r'Model token limit \(10\) exceeded before any response was generated.',
    ):
        agent.run_sync('Hello', model_settings=ModelSettings(max_tokens=10))

    with pytest.raises(
        OutputTokenLimitExceeded,
        match=r'Model token limit \(provider default\) exceeded before any response was generated.',
    ):
        agent.run_sync('Hello')


def test_thinking_only_response_with_finish_reason_length():
    def return_thinking_only(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        resp = ModelResponse(parts=[ThinkingPart(content='thinking...')])
        resp.finish_reason = 'length'
        return resp

    agent = Agent(FunctionModel(return_thinking_only), output_type=str)

    with pytest.raises(
        OutputTokenLimitExceeded,
        match=r'Model token limit \(10\) exceeded before any response was generated.',
    ):
        agent.run_sync('Hello', model_settings=ModelSettings(max_tokens=10))

    with pytest.raises(
        OutputTokenLimitExceeded,
        match=r'Model token limit \(provider default\) exceeded before any response was generated.',
    ):
        agent.run_sync('Hello')


class _City(BaseModel):
    name: str
    population: int


@pytest.mark.parametrize('output_type', [NativeOutput(_City), PromptedOutput(_City)], ids=['native', 'prompted'])
def test_truncated_structured_output_raises_without_retry(output_type: NativeOutput[_City] | PromptedOutput[_City]):
    """JSON the token limit cut off would be cut off again on a retry with the same limit, so it isn't retried."""
    calls = 0

    def truncated(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart('{"name": "Paris", "popu')], finish_reason='length')

    agent = Agent(FunctionModel(truncated), output_type=output_type, retries=3)

    with pytest.raises(
        OutputTokenLimitExceeded,
        match=r'Model token limit \(10\) exceeded while generating structured output, resulting in incomplete JSON\.',
    ):
        agent.run_sync('Hello', model_settings=ModelSettings(max_tokens=10))
    assert calls == 1

    with pytest.raises(OutputTokenLimitExceeded, match=r'Model token limit \(provider default\) exceeded'):
        agent.run_sync('Hello')


def test_structured_output_that_validates_is_accepted_despite_finish_reason_length():
    def complete(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('{"name": "Paris", "population": 2}')], finish_reason='length')

    agent = Agent(FunctionModel(complete), output_type=NativeOutput(_City))
    assert agent.run_sync('Hello').output == _City(name='Paris', population=2)


def test_output_validator_retry_with_finish_reason_length_is_retried():
    """Only a validation failure is blamed on the token limit: an output validator's `ModelRetry` is still retried."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        population = 2 if len(messages) == 1 else 3
        return ModelResponse(
            parts=[TextPart(f'{{"name": "Paris", "population": {population}}}')], finish_reason='length'
        )

    agent = Agent(FunctionModel(respond), output_type=NativeOutput(_City))

    @agent.output_validator
    def check(output: _City) -> _City:
        if output.population < 3:
            raise ModelRetry('Population is too small.')
        return output

    assert agent.run_sync('Hello').output == _City(name='Paris', population=3)


@pytest.mark.parametrize('rejected_by', ['schema', 'output_validator'])
def test_json_that_parses_but_is_rejected_with_finish_reason_length_is_retried(rejected_by: str):
    """Only JSON cut off before it's complete is blamed on the token limit: JSON that parses but is rejected is retried."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('{"name": "Paris", "population": 3}')])
        first = '{"name": "Paris"}' if rejected_by == 'schema' else '{"name": "Paris", "population": 2}'
        return ModelResponse(parts=[TextPart(first)], finish_reason='length')

    agent = Agent(FunctionModel(respond), output_type=NativeOutput(_City))

    @agent.output_validator
    def check(output: _City) -> _City:
        if output.population < 3:
            _City.model_validate({'name': output.name})  # raises `ValidationError`: `population` is missing
        return output

    assert agent.run_sync('Hello').output == _City(name='Paris', population=3)


def test_text_output_function_validation_error_with_finish_reason_length_is_retried():
    """A `TextOutput` function parses text itself, so its `ValidationError` keeps its retry even when cut off."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart('{"name": "Paris", "popu')], finish_reason='length')
        return ModelResponse(parts=[TextPart('{"name": "Paris", "population": 2}')])

    def parse(text: str) -> _City:
        return _City.model_validate_json(text)

    agent = Agent(FunctionModel(respond), output_type=TextOutput(parse))
    assert agent.run_sync('Hello').output == _City(name='Paris', population=2)


@pytest.mark.parametrize('mode', ['run', 'iter'])
@pytest.mark.parametrize(
    'args',
    ['{"name": "Paris", "popu', {}, ''],
    # Anthropic sends `{}` for a tool call it cut off, and no input when streamed.
    ids=['partial_json', 'empty_dict', 'empty_str'],
)
async def test_truncated_output_tool_call_raises_without_retry(mode: str, args: str | dict[str, str]):
    """Output tool arguments the token limit cut off would be cut off again on a retry with the same limit."""
    calls = 0

    def truncated(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)], finish_reason='length')

    agent = Agent(FunctionModel(truncated), output_type=ToolOutput(_City), retries=3)
    settings = ModelSettings(max_tokens=10)

    with pytest.raises(
        IncompleteToolCall,
        match=r'Model token limit \(10\) exceeded while generating a tool call, resulting in incomplete arguments\.',
    ):
        if mode == 'run':
            await agent.run('Hello', model_settings=settings)
        else:
            async with agent.iter('Hello', model_settings=settings) as agent_run:
                async for _ in agent_run:
                    pass
    assert calls == 1


@pytest.mark.parametrize('end_strategy', ['early', 'graceful', 'exhaustive'])
async def test_truncated_output_tool_call_raises_without_output_retries_left(end_strategy: EndStrategy):
    """With no output retries configured, cut-off output tool arguments still raise `IncompleteToolCall`."""
    calls = 0

    def truncated(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, '{"name": "Paris", "popu')], finish_reason='length'
        )

    agent = Agent(
        FunctionModel(truncated), output_type=ToolOutput(_City), retries={'output': 0}, end_strategy=end_strategy
    )

    with pytest.raises(
        IncompleteToolCall,
        match=r'Model token limit \(10\) exceeded while generating a tool call, resulting in incomplete arguments\.',
    ):
        await agent.run('Hello', model_settings=ModelSettings(max_tokens=10))
    assert calls == 1


@pytest.mark.parametrize(
    'first',
    ['{"name": "Paris"}', {'name': 'Paris'}, '["Paris", 2]', '{"name": "Paris", "population": 2}'],
    ids=['schema', 'schema_dict', 'non_object', 'output_validator'],
)
def test_output_tool_args_that_parse_but_are_rejected_with_finish_reason_length_are_retried(
    first: str | dict[str, str],
):
    """Only arguments cut off before they're complete are blamed on the token limit: arguments that parse are retried."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_name = info.output_tools[0].name
        if len(messages) > 1:
            return ModelResponse(parts=[ToolCallPart(tool_name, '{"name": "Paris", "population": 3}')])
        return ModelResponse(parts=[ToolCallPart(tool_name, first)], finish_reason='length')

    agent = Agent(FunctionModel(respond), output_type=ToolOutput(_City))

    @agent.output_validator
    def check(output: _City) -> _City:
        if output.population < 3:
            raise ModelRetry('Population is too small.')
        return output

    assert agent.run_sync('Hello').output == _City(name='Paris', population=3)


class _LengthFunctionModel(FunctionModel):
    """A `FunctionModel` whose streamed responses end at the token limit, which a stream function can't say."""

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as response:
            response.finish_reason = 'length'
            yield response


@pytest.mark.parametrize('last', [True, False], ids=['last', 'not_last'])
async def test_streamed_output_tool_call_with_empty_args_is_cut_off_only_when_last(last: bool):
    """In `run_stream()`, as in `run()`, only the tool call the response ended on can have been cut off by the token limit.

    Not a VCR test: no provider reliably ends a response at `max_tokens` with an empty-args output tool call followed by
    another part, so the stream is scripted; `test_anthropic_tool_output_cut_off_by_max_tokens` records the last-part case.
    """

    async def stream(_: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        yield {0: DeltaToolCall(name=info.output_tools[0].name, json_args='')}
        if not last:
            yield {1: DeltaToolCall(name='other_tool', json_args='{"a": ')}

    agent = Agent(_LengthFunctionModel(stream_function=stream), output_type=ToolOutput(_City))

    with pytest.raises(UnexpectedModelBehavior) as exc_info:
        async with agent.run_stream('Hello') as result:
            await result.get_output()
    if last:
        assert isinstance(exc_info.value, IncompleteToolCall)
    else:
        assert str(exc_info.value) == snapshot(
            'Output validation failed during streaming, and retries are not supported in `run_stream()`'
        )


def test_truncated_output_tool_call_does_not_override_valid_output_in_same_response():
    """With `'exhaustive'`, a valid output tool call still wins over a later one the token limit cut off."""
    calls = 0

    def respond(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        tool_name = info.output_tools[0].name
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name, '{"name": "Paris", "population": 2}', tool_call_id='valid'),
                ToolCallPart(tool_name, '{"name": "Lyon", "popu', tool_call_id='cut_off'),
            ],
            finish_reason='length',
        )

    agent = Agent(FunctionModel(respond), output_type=ToolOutput(_City), end_strategy='exhaustive')
    result = agent.run_sync('Hello')
    assert result.output == _City(name='Paris', population=2)
    assert calls == 1
    tool_returns = [part for part in result.new_messages()[-1].parts if isinstance(part, ToolReturnPart)]
    assert [(part.tool_call_id, part.content) for part in tool_returns] == snapshot(
        [('valid', 'Final result processed.'), ('cut_off', 'Output tool not used - output failed validation.')]
    )


def test_truncated_text_output_is_returned():
    """Plain text has no shape to validate, so text the token limit cut off is the output; `finish_reason` says so."""

    def truncated(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('The capital of France is Pa')], finish_reason='length')

    result = Agent(FunctionModel(truncated)).run_sync('Hello')
    assert result.output == 'The capital of France is Pa'
    assert result.response.finish_reason == 'length'


def test_model_requests_blocked(env: TestEnv):
    try:
        env.set('GEMINI_API_KEY', 'foobar')
        agent = Agent('google:gemini-3-flash-preview', output_type=tuple[str, str], defer_model_check=True)

        with pytest.raises(RuntimeError, match='Model requests are not allowed, since ALLOW_MODEL_REQUESTS is False'):
            agent.run_sync('Hello')
    except ImportError:  # pragma: lax no cover
        pytest.skip('google-genai not installed')


def test_override_model(env: TestEnv):
    env.set('GEMINI_API_KEY', 'foobar')
    agent = Agent('google:gemini-3-flash-preview', output_type=tuple[int, str], defer_model_check=True)

    with agent.override(model='test'):
        result = agent.run_sync('Hello')
        assert result.output == snapshot((0, 'a'))


def test_set_model(env: TestEnv):
    env.set('GEMINI_API_KEY', 'foobar')
    agent = Agent(output_type=tuple[int, str])

    agent.model = 'test'

    result = agent.run_sync('Hello')
    assert result.output == snapshot((0, 'a'))


def test_override_model_no_model():
    agent = Agent(output_type=tuple[int, str])

    with agent.override(model='test'):
        result = agent.run_sync('Hello')
    assert result.output == snapshot((0, 'a'))


def test_run_without_model():
    agent = Agent()

    with pytest.raises(UserError, match=r'`model` must either be set on the agent or included when calling it\.'):
        agent.run_sync('Hello')


async def test_agent_name():
    """Not a VCR test: the name comes from the calling frames, before any request is sent."""
    my_agent = Agent('test')

    assert my_agent.name is None

    await my_agent.run('Hello', infer_name=False)
    assert my_agent.name is None

    await my_agent.run('Hello')
    assert my_agent.name == 'my_agent'

    my_iter_agent = Agent('test')

    async with my_iter_agent.iter('Hello', infer_name=False) as agent_run:
        async for _ in agent_run:
            pass
    assert my_iter_agent.name is None

    async with my_iter_agent.iter('Hello') as agent_run:
        async for _ in agent_run:
            pass
    assert my_iter_agent.name == 'my_iter_agent'

    my_wrapper = WrapperAgent(Agent('test'))

    async with my_wrapper.iter('Hello', infer_name=False) as agent_run:
        async for _ in agent_run:
            pass
    assert my_wrapper.name is None

    async with my_wrapper.iter('Hello') as agent_run:
        async for _ in agent_run:
            pass
    assert my_wrapper.name == 'my_wrapper'

    class MyDriverAgent(Agent[None, str]):
        async def drive(self, user_prompt: str) -> None:
            async with self.iter(user_prompt) as agent_run:
                async for _ in agent_run:
                    pass

    class MyIterAgent(Agent[None, str]):
        @asynccontextmanager
        async def iter(self, user_prompt: str) -> AsyncGenerator[AgentRun[None, str]]:  # pyright: ignore[reportIncompatibleMethodOverride]
            async with super().iter(user_prompt) as agent_run:
                yield agent_run

    my_driver_agent = MyDriverAgent('test', deps_type=type(None))
    await my_driver_agent.drive('Hello')
    assert my_driver_agent.name == 'my_driver_agent'

    my_iter_override_agent = MyIterAgent('test', deps_type=type(None))
    async with my_iter_override_agent.iter('Hello') as agent_run:
        async for _ in agent_run:
            pass
    assert my_iter_override_agent.name == 'my_iter_override_agent'

    agents = [Agent('test')]
    await agents[0].run('Hello')
    assert agents[0].name is None


async def test_agent_name_through_subclass_methods():
    """An agent's own method that calls an entry point names the agent after its caller's variable, not `self`.

    Not a VCR test: the name comes from the calling frames, before any request is sent.
    """

    class MyAgent(Agent[None, str]):
        async def run(self, user_prompt: str) -> AgentRunResult[str]:  # pyright: ignore[reportIncompatibleMethodOverride]
            return await super().run(user_prompt)

        @asynccontextmanager
        async def run_stream(self, user_prompt: str) -> AsyncGenerator[StreamedRunResult[None, str]]:  # pyright: ignore[reportIncompatibleMethodOverride]
            async with super().run_stream(user_prompt) as result:
                yield result

    class MySubAgent(MyAgent):
        async def run(self, user_prompt: str) -> AgentRunResult[str]:
            return await super().run(user_prompt)

    class MyHelperAgent(Agent[None, str]):
        async def ask(self, user_prompt: str) -> str:
            result = await self.run(user_prompt)
            return result.output

    class MyWrapper(WrapperAgent[None, str]):
        async def run(self, user_prompt: str) -> AgentRunResult[str]:  # pyright: ignore[reportIncompatibleMethodOverride]
            return await super().run(user_prompt)

    @dataclass
    class Holder:
        agent: MyAgent

    my_agent = MyAgent('test', deps_type=type(None))
    await my_agent.run('Hello')
    assert my_agent.name == 'my_agent'

    my_stream_agent = MyAgent('test', deps_type=type(None))
    async with my_stream_agent.run_stream('Hello') as result:
        await result.get_output()
    assert my_stream_agent.name == 'my_stream_agent'

    my_sub_agent = MySubAgent('test', deps_type=type(None))
    await my_sub_agent.run('Hello')
    assert my_sub_agent.name == 'my_sub_agent'

    my_helper_agent = MyHelperAgent('test', deps_type=type(None))
    await my_helper_agent.ask('Hello')
    assert my_helper_agent.name == 'my_helper_agent'

    my_wrapper = MyWrapper(Agent('test'))
    await my_wrapper.run('Hello')
    assert my_wrapper.name == 'my_wrapper'

    # The caller binds the agent to no variable, as with a plain `Agent`.
    holder = Holder(MyAgent('test', deps_type=type(None)))
    await holder.agent.run('Hello')
    assert holder.agent.name is None


def test_agent_name_through_subclass_sync_method():
    """A sync override, like a `run_sync` that calls `super().run_sync()`, names the agent after its caller's variable.

    Not a VCR test: the name comes from the calling frames, before any request is sent.
    """

    class MyAgent(Agent[None, str]):
        def run_sync(self, user_prompt: str) -> AgentRunResult[str]:  # pyright: ignore[reportIncompatibleMethodOverride]
            return super().run_sync(user_prompt)

    my_agent = MyAgent('test', deps_type=type(None))
    my_agent.run_sync('Hello')
    assert my_agent.name == 'my_agent'


def test_agent_name_inferred_from_realtime():
    # `realtime()` infers the agent name from the calling frame like `run`/`iter`, so an unnamed agent's
    # realtime session span is labelled with the variable name rather than a generic fallback.
    my_realtime_agent = Agent('test')

    assert my_realtime_agent.name is None

    my_realtime_agent.realtime('openai:gpt-realtime')
    assert my_realtime_agent.name == 'my_realtime_agent'


async def test_agent_name_already_set():
    my_agent = Agent('test', name='fig_tree')

    assert my_agent.name == 'fig_tree'

    await my_agent.run('Hello')
    assert my_agent.name == 'fig_tree'


def test_infer_name_keeps_name_already_set():
    """`_infer_name` keeps a name another thread's run set after this run's entry point found the agent unnamed.

    Naming the agent at construction stands in for the other thread. Not a public-API test: the race needs
    another thread to name the agent between the entry point's `name` check and `_infer_name`, and no public
    hook runs there.
    """
    my_agent = Agent('test', name='fig_tree')

    # Makes this test the caller frame, which holds the agent as `my_agent`, so an `_infer_name`
    # that overwrote the set name would rename the agent.
    def entry_point() -> None:
        my_agent._infer_name(inspect.currentframe())  # pyright: ignore[reportPrivateUsage]

    entry_point()
    assert my_agent.name == 'fig_tree'


def test_infer_name_keeps_first_name_of_racing_threads(monkeypatch: pytest.MonkeyPatch):
    """A run keeps the name another thread's run inferred while this run read its caller's frame.

    Thread A's run passes the `name` checks, then waits while thread B's run infers the name `b_agent`, then
    finds its own name `a_agent`. Not a public-API test: the race needs B to name the agent while A's
    `_infer_name` reads its caller's frame, and no public hook runs there.
    """
    shared = Agent('test')
    a_checked = threading.Event()
    b_named = threading.Event()
    entry_point_caller = AbstractAgent._entry_point_caller  # pyright: ignore[reportPrivateUsage]

    def gated_entry_point_caller(self: AbstractAgent[object, str], function_frame: FrameType) -> FrameType | None:
        if threading.current_thread().name == 'A':
            a_checked.set()
            b_named.wait(READINESS_WAIT_TIMEOUT)
        return entry_point_caller(self, function_frame)

    monkeypatch.setattr(AbstractAgent, '_entry_point_caller', gated_entry_point_caller)

    def run_a() -> None:
        a_agent = shared
        a_agent.run_sync('Hello')

    def run_b() -> None:
        a_checked.wait(READINESS_WAIT_TIMEOUT)
        b_agent = shared
        try:
            b_agent.run_sync('Hello')
        finally:
            b_named.set()

    threads = [threading.Thread(target=run_a, name='A'), threading.Thread(target=run_b, name='B')]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(READINESS_WAIT_TIMEOUT)
    assert shared.name == 'b_agent'


async def test_agent_name_changes():
    my_agent = Agent('test')

    await my_agent.run('Hello')
    assert my_agent.name == 'my_agent'

    new_agent = my_agent
    del my_agent

    await new_agent.run('Hello')
    assert new_agent.name == 'my_agent'


def test_agent_name_override():
    agent = Agent('test', name='custom_name')

    with agent.override(name='overridden_name'):
        agent.run_sync('Hello')
        assert agent.name == 'overridden_name'


def test_name_from_global(create_module: Callable[[str], Any]):
    module_code = """
from pydantic_ai import Agent

my_agent = Agent('test')

def foo():
    result = my_agent.run_sync('Hello')
    return result.output
"""

    mod = create_module(module_code)

    assert mod.my_agent.name is None
    assert mod.foo() == snapshot('success (no tool calls)')
    assert mod.my_agent.name == 'my_agent'


class OutputType(BaseModel):
    """Result type used by multiple tests."""

    value: str


class OutputTypeWithCount(BaseModel):
    """Result type with an additional int field, used to test schema validation failures."""

    value: str
    count: int


class TestMultipleToolCalls:
    """Tests for scenarios where multiple tool calls are made in a single response."""

    # NOTE: When changing tests in this class:
    # 1. Follow the existing order
    # 2. Update tests in `tests/test_streaming.py::TestMultipleToolCalls` as well

    def test_early_strategy_stops_after_first_final_result(self):
        """Test that 'early' strategy stops processing regular tools after first final result."""
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('final_result', {'value': 'final'}),
                    ToolCallPart('regular_tool', {'x': 1}),
                    ToolCallPart('another_tool', {'y': 2}),
                    ToolCallPart('deferred_tool', {'x': 3}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='early')

        @agent.tool_plain
        def regular_tool(x: int) -> int:  # pragma: no cover
            """A regular tool that should not be called."""
            tool_called.append('regular_tool')
            return x

        @agent.tool_plain
        def another_tool(y: int) -> int:  # pragma: no cover
            """Another tool that should not be called."""
            tool_called.append('another_tool')
            return y

        async def defer(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
            return replace(tool_def, kind='external')

        @agent.tool_plain(prepare=defer)
        def deferred_tool(x: int) -> int:  # pragma: no cover
            return x + 1

        result = agent.run_sync('test early strategy')
        messages = result.all_messages()

        # Verify no tools were called after final result
        assert tool_called == []

        # Verify we got tool returns for all calls
        assert messages == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test early strategy', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'final'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(tool_name='regular_tool', args={'x': 1}, tool_call_id=IsStr()),
                        ToolCallPart(tool_name='another_tool', args={'y': 2}, tool_call_id=IsStr()),
                        ToolCallPart(tool_name='deferred_tool', args={'x': 3}, tool_call_id=IsStr()),
                    ],
                    usage=RequestUsage(input_tokens=53, output_tokens=17),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                        ToolReturnPart(
                            tool_name='another_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                        ToolReturnPart(
                            tool_name='deferred_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    @pytest.mark.parametrize('output_mode', ['native', 'prompted', 'auto'])
    def test_early_strategy_prefers_structured_text_output_over_tool_calls(self, output_mode: str):
        """Under 'early', valid structured output text in the same response as function tool calls is the final
        result, so the function tools are skipped and the run ends. This covers `NativeOutput`, `PromptedOutput`,
        and a bare structured type (auto mode) — all of which validate the text against a schema, so a valid
        output is a deliberate final result rather than the incidental preamble a plain `str` output would be.

        A `FunctionModel` is used because it's the only way to reliably construct the response shape
        (structured output text co-emitted with a function tool call) that motivated this behavior; real
        models produce it only occasionally, e.g. Claude on Bedrock (see #6277).
        """
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        TextPart(content='{"value": "final"}'),
                        ToolCallPart('regular_tool', {'x': 1}),
                    ],
                )
            return ModelResponse(parts=[TextPart(content='{"value": "after tool"}')])  # pragma: no cover

        if output_mode == 'native':
            output_type = NativeOutput(OutputType)
        elif output_mode == 'prompted':
            output_type = PromptedOutput(OutputType)
        else:
            output_type = OutputType
        agent = Agent(FunctionModel(return_model), output_type=output_type, end_strategy='early')

        @agent.tool_plain
        def regular_tool(x: int) -> int:  # pragma: no cover
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early structured output')

        assert result.output == OutputType(value='final')
        assert tool_called == []
        # The skipped tool call is recorded so the message history has no dangling tool call.
        messages = result.all_messages()
        assert isinstance(messages[-1], ModelRequest)
        skipped = messages[-1].parts[0]
        assert isinstance(skipped, ToolReturnPart)
        assert skipped.tool_name == 'regular_tool'
        assert skipped.content == 'Tool not executed - a final result was already processed.'

    def test_early_strategy_falls_back_to_tools_when_output_text_is_invalid(self):
        """Under 'early', text that doesn't validate as the output type isn't a final result, so the
        co-emitted function tool still runs (prompted output is the realistic route to invalid text)."""
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        TextPart(content='let me look that up'),
                        ToolCallPart('regular_tool', {'x': 1}),
                    ],
                )
            return ModelResponse(parts=[TextPart(content='{"value": "after tool"}')])

        agent = Agent(FunctionModel(return_model), output_type=PromptedOutput(OutputType), end_strategy='early')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early fallback')

        assert result.output == OutputType(value='after tool')
        assert tool_called == ['regular_tool']

    def test_early_strategy_prefers_image_output_over_tool_calls(self):
        """Under 'early', an image output in the same response as function tool calls is the final result,
        so the function tools are skipped and the run ends."""
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        FilePart(content=BinaryImage(data=b'image', media_type='image/png')),
                        ToolCallPart('regular_tool', {'x': 1}),
                    ],
                )
            return ModelResponse(  # pragma: no cover
                parts=[FilePart(content=BinaryImage(data=b'after', media_type='image/png'))]
            )

        agent = Agent(
            FunctionModel(return_model, profile=ModelProfile(supports_image_output=True)),
            output_type=BinaryImage,
            end_strategy='early',
        )

        @agent.tool_plain
        def regular_tool(x: int) -> int:  # pragma: no cover
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early image output')

        assert isinstance(result.output, BinaryImage)
        assert result.output.data == b'image'
        assert tool_called == []

    def test_early_strategy_runs_tools_when_image_output_absent(self):
        """Under 'early' with image output, a response with only a function tool call (no image) has no
        final result yet, so the tool runs and the run continues until an image is returned."""
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('regular_tool', {'x': 1})])
            return ModelResponse(parts=[FilePart(content=BinaryImage(data=b'image', media_type='image/png'))])

        agent = Agent(
            FunctionModel(return_model, profile=ModelProfile(supports_image_output=True)),
            output_type=BinaryImage,
            end_strategy='early',
        )

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early image absent')

        assert isinstance(result.output, BinaryImage)
        assert result.output.data == b'image'
        assert tool_called == ['regular_tool']

    def test_non_early_strategy_runs_tools_alongside_structured_text_output(self):
        """The early-output behavior is 'early'-only: under the default 'graceful' strategy the co-emitted
        function tools still run and the run continues, so their results can inform the eventual output."""
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        TextPart(content='{"value": "final"}'),
                        ToolCallPart('regular_tool', {'x': 1}),
                    ],
                )
            return ModelResponse(parts=[TextPart(content='{"value": "after tool"}')])

        agent = Agent(FunctionModel(return_model), output_type=NativeOutput(OutputType), end_strategy='graceful')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test graceful structured output')

        assert result.output == OutputType(value='after tool')
        assert tool_called == ['regular_tool']

    @pytest.mark.parametrize('output_type', ['str', 'text_fallback'])
    def test_early_strategy_does_not_preempt_tools_for_plain_text_output(self, output_type: str):
        """Under 'early', plain/unstructured text output (`output_type=str`, or a `str` fallback in a larger
        schema) must NOT preempt a co-emitted function tool: unlike native/prompted output, the model isn't
        told its text is the final answer, so its preamble shouldn't silently skip the tool. The tool runs."""
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                # Preamble text (a valid `str`) emitted alongside a function tool call.
                return ModelResponse(
                    parts=[TextPart(content='Let me look that up.'), ToolCallPart('regular_tool', {'x': 1})]
                )
            return ModelResponse(parts=[TextPart(content='the answer')])

        configured_output = str if output_type == 'str' else [OutputType, str]
        agent = Agent(FunctionModel(return_model), output_type=configured_output, end_strategy='early')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early plain text')

        assert result.output == 'the answer'
        assert tool_called == ['regular_tool']

    def test_early_strategy_does_not_preempt_output_tool_calls(self):
        """Under 'early', structured non-tool output (here, an image) must not preempt a co-emitted output tool
        call: the output tool produces the final result. This exercises the tool-kind gate — with only a plain
        function tool the image would win, but an output tool call must be executed normally."""

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        FilePart(content=BinaryImage(data=b'image', media_type='image/png')),
                        ToolCallPart('final_output', {'value': 'from tool'}),
                    ],
                )
            return ModelResponse(parts=[TextPart(content='done')])  # pragma: no cover

        agent = Agent(
            FunctionModel(return_model, profile=ModelProfile(supports_image_output=True)),
            output_type=[ToolOutput(OutputType, name='final_output'), BinaryImage],
            end_strategy='early',
        )

        result = agent.run_sync('test early does not preempt output tool')

        assert result.output == OutputType(value='from tool')

    def test_early_strategy_does_not_preempt_deferred_tool_calls(self):
        """Under 'early', valid structured output must not preempt a co-emitted deferred (external) tool call:
        the deferred call is still surfaced as `DeferredToolRequests` rather than being silently dropped. This
        exercises the tool-kind gate for a structured text output that would otherwise win."""

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        TextPart(content='{"value": "final"}'),
                        ToolCallPart('external_tool', {}),
                    ],
                )
            return ModelResponse(parts=[TextPart(content='{"value": "after"}')])  # pragma: no cover

        agent = Agent(
            FunctionModel(return_model),
            output_type=[NativeOutput(OutputType), DeferredToolRequests],
            toolsets=[ExternalToolset(tool_defs=[ToolDefinition(name='external_tool', kind='external')])],
            end_strategy='early',
        )

        result = agent.run_sync('test early does not preempt deferred tool')

        assert isinstance(result.output, DeferredToolRequests)
        assert [call.tool_name for call in result.output.calls] == ['external_tool']

    def test_early_strategy_skips_unknown_tool_call_when_structured_output_wins(self):
        """Under 'early', valid structured output ends the run even when co-emitted with an unknown
        (hallucinated) tool call: the unknown call has no definition, so it's treated like a function tool and
        recorded as skipped — matching how `'early'` already handles unknown calls once an output tool wins.
        This is the only coverage for the missing-`tool_def` arm of the kind gate."""

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        TextPart(content='{"value": "final"}'),
                        ToolCallPart('does_not_exist', {}),
                    ],
                )
            return ModelResponse(parts=[TextPart(content='{"value": "after"}')])  # pragma: no cover

        agent = Agent(FunctionModel(return_model), output_type=NativeOutput(OutputType), end_strategy='early')

        result = agent.run_sync('test early unknown tool')

        assert result.output == OutputType(value='final')
        messages = result.all_messages()
        assert isinstance(messages[-1], ModelRequest)
        skipped = messages[-1].parts[0]
        assert isinstance(skipped, ToolReturnPart)
        assert skipped.tool_name == 'does_not_exist'
        assert skipped.content == 'Tool not executed - a final result was already processed.'

    def test_early_strategy_falls_back_to_tools_when_image_output_is_invalid(self):
        """Under 'early', an image that fails output validation isn't a final result, so the co-emitted
        function tool runs — mirroring the invalid-text fallback rather than consuming an output retry."""
        tool_called: list[str] = []

        def return_model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        FilePart(content=BinaryImage(data=b'bad', media_type='image/png')),
                        ToolCallPart('regular_tool', {'x': 1}),
                    ],
                )
            return ModelResponse(parts=[FilePart(content=BinaryImage(data=b'good', media_type='image/png'))])

        agent = Agent(
            FunctionModel(return_model, profile=ModelProfile(supports_image_output=True)),
            output_type=BinaryImage,
            end_strategy='early',
        )

        @agent.output_validator
        def reject_bad_image(image: BinaryImage) -> BinaryImage:
            if image.data == b'bad':
                raise ModelRetry('image rejected')
            return image

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early invalid image')

        assert isinstance(result.output, BinaryImage)
        assert result.output.data == b'good'
        assert tool_called == ['regular_tool']

    def test_early_strategy_does_not_call_additional_output_tools(self):
        """Test that 'early' strategy does not execute additional output tool functions."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            """Process first output."""
            output_tools_called.append('first')
            return output

        def process_second(output: OutputType) -> OutputType:  # pragma: no cover
            """Process second output."""
            output_tools_called.append('second')
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'first'}),
                    ToolCallPart('second_output', {'value': 'second'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='early',
        )

        result = agent.run_sync('test early output tools')

        # Verify the result came from the first output tool
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'first'

        # Verify only the first output tool was called
        assert output_tools_called == ['first']

        # Verify we got tool returns in the correct order
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test early output tools', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='first_output', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='second_output',
                            args={'value': 'second'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=54, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='first_output',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='second_output',
                            content='Output tool not used - a final result was already processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_early_strategy_uses_first_final_result(self):
        """Test that 'early' strategy uses the first final result and ignores subsequent ones."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('final_result', {'value': 'first'}),
                    ToolCallPart('final_result', {'value': 'second'}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='early')
        result = agent.run_sync('test multiple final results')
        messages = result.all_messages()

        # Verify the result came from the first final tool
        assert result.output.value == 'first'

        # Verify we got appropriate tool returns
        assert messages == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test multiple final results', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'second'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                    ],
                    usage=RequestUsage(input_tokens=54, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Output tool not used - a final result was already processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_early_strategy_with_final_result_in_middle(self):
        """Test that 'early' strategy stops at first final result, regardless of position."""
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('regular_tool', {'x': 1}),
                    ToolCallPart('final_result', {'value': 'final'}),
                    ToolCallPart('another_tool', {'y': 2}),
                    ToolCallPart('unknown_tool', {'value': '???'}),
                    ToolCallPart('deferred_tool', {'x': 5}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='early')

        @agent.tool_plain
        def regular_tool(x: int) -> int:  # pragma: no cover
            """A regular tool that should not be called."""
            tool_called.append('regular_tool')
            return x

        @agent.tool_plain
        def another_tool(y: int) -> int:  # pragma: no cover
            """A tool that should not be called."""
            tool_called.append('another_tool')
            return y

        async def defer(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
            return replace(tool_def, kind='external')

        @agent.tool_plain(prepare=defer)
        def deferred_tool(x: int) -> int:  # pragma: no cover
            return x + 1

        result = agent.run_sync('test early strategy with final result in middle')

        # Verify no tools were called
        assert tool_called == []

        # Verify we got appropriate tool returns
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='test early strategy with final result in middle', timestamp=IsNow(tz=UTC)
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='regular_tool', args={'x': 1}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'final'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(tool_name='another_tool', args={'y': 2}, tool_call_id=IsStr()),
                        ToolCallPart(tool_name='unknown_tool', args={'value': '???'}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='deferred_tool',
                            args={'x': 5},
                            tool_call_id=IsStr(),
                        ),
                    ],
                    usage=RequestUsage(input_tokens=58, output_tokens=22),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                            outcome='skipped',
                        ),
                        ToolReturnPart(
                            tool_name='another_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                        ToolReturnPart(
                            content='Tool not executed - a final result was already processed.',
                            tool_name='unknown_tool',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                        ToolReturnPart(
                            tool_name='deferred_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_early_strategy_with_external_tool_call(self):
        """Test that early strategy handles external tool calls correctly.

        Streaming and non-streaming modes differ in how they choose the final result:
        - Streaming: First tool call (in response order) that can produce a final result (output or deferred)
        - Non-streaming: First output tool (if none called, all deferred tools become final result)

        See https://github.com/pydantic/pydantic-ai/issues/3636#issuecomment-3618800480 for details.
        """
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('external_tool'),
                    ToolCallPart('final_result', {'value': 'final'}),
                    ToolCallPart('regular_tool', {'x': 1}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[OutputType, DeferredToolRequests],
            toolsets=[
                ExternalToolset(
                    tool_defs=[
                        ToolDefinition(
                            name='external_tool',
                            kind='external',
                        )
                    ]
                )
            ],
            end_strategy='early',
        )

        @agent.tool_plain
        def regular_tool(x: int) -> int:  # pragma: no cover
            """A regular tool that should not be called."""
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early strategy with external tool call')
        assert result.output == snapshot(OutputType(value='final'))
        messages = result.all_messages()

        # Verify no tools were called
        assert tool_called == []

        # Verify we got appropriate tool returns
        assert messages == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(content='test early strategy with external tool call', timestamp=IsNow(tz=UTC))
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='external_tool', tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'final'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='regular_tool',
                            args={'x': 1},
                            tool_call_id=IsStr(),
                        ),
                    ],
                    usage=RequestUsage(input_tokens=57, output_tokens=11),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                        ToolReturnPart(
                            tool_name='external_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_early_strategy_with_deferred_tool_call(self):
        """Test that early strategy handles deferred tool calls correctly."""
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('deferred_tool', tool_call_id='deferred_tool'),
                    ToolCallPart('regular_tool', {'x': 1}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[str, DeferredToolRequests],
            end_strategy='early',
        )

        @agent.tool_plain
        def deferred_tool() -> int:
            raise CallDeferred

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early strategy with deferred tool call')
        assert result.output == snapshot(
            DeferredToolRequests(
                calls=[ToolCallPart(tool_name='deferred_tool', tool_call_id=IsStr())],
                validated_args={'deferred_tool': {}},
            )
        )
        messages = result.all_messages()

        # Verify regular tool was called
        assert tool_called == ['regular_tool']

        # Verify we got appropriate tool returns
        assert messages == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(content='test early strategy with deferred tool call', timestamp=IsNow(tz=UTC))
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='deferred_tool', tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='regular_tool',
                            args={'x': 1},
                            tool_call_id=IsStr(),
                        ),
                    ],
                    usage=RequestUsage(input_tokens=57, output_tokens=6),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content=1,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'deferred_pause': True}},
                ),
            ]
        )

    def test_early_strategy_does_not_apply_to_tool_calls_without_final_tool(self):
        """Test that 'early' strategy does not apply to tool calls when no output tool is called."""
        tool_called: list[str] = []
        agent = Agent(TestModel(), output_type=OutputType, end_strategy='early')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            """A regular tool that should be called."""
            tool_called.append('regular_tool')
            return x

        result = agent.run_sync('test early strategy with regular tool calls')

        # Verify the regular tool was executed
        assert tool_called == ['regular_tool']

        # Verify we got appropriate tool returns
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='test early strategy with regular tool calls',
                            timestamp=IsNow(tz=UTC),
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='regular_tool',
                            args={'x': 0},
                            tool_call_id=IsStr(),
                        )
                    ],
                    usage=RequestUsage(input_tokens=57, output_tokens=4),
                    model_name='test',
                    model_id='test:test',
                    timestamp=IsNow(tz=UTC),
                    provider_name='test',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content=0,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'a'}, tool_call_id=IsStr(), tool_kind='output'
                        )
                    ],
                    usage=RequestUsage(input_tokens=58, output_tokens=9),
                    model_name='test',
                    model_id='test:test',
                    timestamp=IsNow(tz=UTC),
                    provider_name='test',
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_graceful_strategy_executes_function_tools_but_skips_output_tools(self):
        """Test that 'graceful' strategy executes function tools but skips remaining output tools."""
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('final_result', {'value': 'first'}),
                    ToolCallPart('regular_tool', {'x': 42}),
                    ToolCallPart('another_tool', {'y': 2}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='graceful')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            """A regular tool that should be called."""
            tool_called.append('regular_tool')
            return x

        @agent.tool_plain
        def another_tool(y: int) -> int:
            """Another tool that should be called."""
            tool_called.append('another_tool')
            return y

        result = agent.run_sync('test graceful strategy')

        # Verify the result came from the output tool
        assert result.output.value == 'first'

        # Verify all function tools were called
        assert sorted(tool_called) == sorted(['regular_tool', 'another_tool'])

        # Verify we got tool returns in the correct order
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test graceful strategy', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(tool_name='regular_tool', args={'x': 42}, tool_call_id=IsStr()),
                        ToolCallPart(tool_name='another_tool', args={'y': 2}, tool_call_id=IsStr()),
                    ],
                    usage=RequestUsage(input_tokens=53, output_tokens=13),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content=42,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='another_tool', content=2, tool_call_id=IsStr(), timestamp=IsNow(tz=UTC)
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_graceful_strategy_does_not_call_additional_output_tools(self):
        """Test that 'graceful' strategy does not execute additional output tool functions."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            """Process first output."""
            output_tools_called.append('first')
            return output

        def process_second(output: OutputType) -> OutputType:  # pragma: no cover
            """Process second output."""
            output_tools_called.append('second')
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'first'}),
                    ToolCallPart('second_output', {'value': 'second'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='graceful',
        )

        result = agent.run_sync('test graceful output tools')

        # Verify the result came from the first output tool
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'first'

        # Verify only the first output tool was called
        assert output_tools_called == ['first']

        # Verify we got tool returns in the correct order
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test graceful output tools', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='first_output', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='second_output',
                            args={'value': 'second'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=54, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='first_output',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='second_output',
                            content='Output tool not used - a final result was already processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_graceful_strategy_uses_first_final_result(self):
        """Test that 'graceful' strategy uses the first final result and ignores subsequent ones."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('final_result', {'value': 'first'}),
                    ToolCallPart('final_result', {'value': 'second'}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='graceful')
        result = agent.run_sync('test multiple final results')
        messages = result.all_messages()

        # Verify the result came from the first final tool
        assert result.output.value == 'first'

        # Verify we got appropriate tool returns
        assert messages == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test multiple final results', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'second'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                    ],
                    usage=RequestUsage(input_tokens=54, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Output tool not used - a final result was already processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_graceful_strategy_with_final_result_in_middle(self):
        """Test that 'graceful' strategy executes function tools but skips output and deferred tools."""
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('regular_tool', {'x': 1}),
                    ToolCallPart('final_result', {'value': 'final'}),
                    ToolCallPart('another_tool', {'y': 2}),
                    ToolCallPart('unknown_tool', {'value': '???'}),
                    ToolCallPart('deferred_tool', {'x': 5}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='graceful')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            """A regular tool that should be called."""
            tool_called.append('regular_tool')
            return x

        @agent.tool_plain
        def another_tool(y: int) -> int:
            """Another tool that should be called."""
            tool_called.append('another_tool')
            return y

        async def defer(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
            return replace(tool_def, kind='external')

        @agent.tool_plain(prepare=defer)
        def deferred_tool(x: int) -> int:  # pragma: no cover
            tool_called.append('deferred_tool')
            return x + 1

        result = agent.run_sync('test graceful strategy with final result in middle')

        # Verify function tools were called but deferred tools were not
        assert sorted(tool_called) == sorted(['regular_tool', 'another_tool'])

        # Verify we got the correct final result
        assert result.output.value == 'final'

        # Verify we got appropriate tool returns
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='test graceful strategy with final result in middle',
                            timestamp=IsNow(tz=UTC),
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='regular_tool', args={'x': 1}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'final'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(tool_name='another_tool', args={'y': 2}, tool_call_id=IsStr()),
                        ToolCallPart(tool_name='unknown_tool', args={'value': '???'}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='deferred_tool',
                            args={'x': 5},
                            tool_call_id=IsStr(),
                        ),
                    ],
                    usage=RequestUsage(input_tokens=58, output_tokens=22),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content=1,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='another_tool',
                            content=2,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            content="Unknown tool name: 'unknown_tool'. Available tools: 'another_tool', 'deferred_tool', 'final_result', 'regular_tool'",
                            tool_name='unknown_tool',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='retried',
                            retry=RetryInfo(cause='unknown_tool', attempt=1, max_retries=1),
                        ),
                        ToolReturnPart(
                            tool_name='deferred_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_strategy_executes_all_tools(self):
        """Test that 'exhaustive' strategy executes all tools while using first final result."""
        tool_called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('regular_tool', {'x': 42}),
                    ToolCallPart('final_result', {'value': 'first'}),
                    ToolCallPart('another_tool', {'y': 2}),
                    ToolCallPart('final_result', {'value': 'second'}),
                    ToolCallPart('unknown_tool', {'value': '???'}),
                    ToolCallPart('deferred_tool', {'x': 4}),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='exhaustive')

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            """A regular tool that should be called."""
            tool_called.append('regular_tool')
            return x

        @agent.tool_plain
        def another_tool(y: int) -> int:
            """Another tool that should be called."""
            tool_called.append('another_tool')
            return y

        async def defer(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
            return replace(tool_def, kind='external')

        @agent.tool_plain(prepare=defer)
        def deferred_tool(x: int) -> int:  # pragma: no cover
            return x + 1

        result = agent.run_sync('test exhaustive strategy')

        # Verify the result came from the first final tool
        assert result.output.value == 'first'

        # Verify all regular tools were called
        assert sorted(tool_called) == sorted(['regular_tool', 'another_tool'])

        # Verify we got tool returns in the correct order
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test exhaustive strategy', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(tool_name='regular_tool', args={'x': 42}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(tool_name='another_tool', args={'y': 2}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='final_result', args={'value': 'second'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(tool_name='unknown_tool', args={'value': '???'}, tool_call_id=IsStr()),
                        ToolCallPart(
                            tool_name='deferred_tool',
                            args={'x': 4},
                            tool_call_id=IsStr(),
                        ),
                    ],
                    usage=RequestUsage(input_tokens=53, output_tokens=27),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='regular_tool',
                            content=42,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='another_tool',
                            content=2,
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Output tool processed, but its value will not be the final result of the agent run.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            content="Unknown tool name: 'unknown_tool'. Available tools: 'another_tool', 'deferred_tool', 'final_result', 'regular_tool'",
                            tool_name='unknown_tool',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='retried',
                            retry=RetryInfo(cause='unknown_tool', attempt=1, max_retries=1),
                        ),
                        ToolReturnPart(
                            tool_name='deferred_tool',
                            content='Tool not executed - a final result was already processed.',
                            tool_call_id=IsStr(),
                            timestamp=IsNow(tz=UTC),
                            outcome='skipped',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_strategy_calls_all_output_tools(self):
        """Test that 'exhaustive' strategy executes all output tool functions."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            """Process first output."""
            output_tools_called.append('first')
            return output

        def process_second(output: OutputType) -> OutputType:
            """Process second output."""
            output_tools_called.append('second')
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'first'}),
                    ToolCallPart('second_output', {'value': 'second'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='exhaustive',
        )

        result = agent.run_sync('test exhaustive output tools')

        # Verify the result came from the first output tool
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'first'

        # Verify both output tools were called
        assert sorted(output_tools_called) == ['first', 'second']

        # Verify we got tool returns in the correct order
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test exhaustive output tools', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='first_output', args={'value': 'first'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='second_output',
                            args={'value': 'second'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=54, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='first_output',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='second_output',
                            content='Output tool processed, but its value will not be the final result of the agent run.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_strategy_invalid_first_valid_second_output(self):
        """Test that exhaustive strategy uses the second valid output when the first is invalid."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            """Process first output - will be invalid."""
            output_tools_called.append('first')
            raise ModelRetry('First output validation failed')

        def process_second(output: OutputType) -> OutputType:
            """Process second output - will be valid."""
            output_tools_called.append('second')
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'invalid'}),
                    ToolCallPart('second_output', {'value': 'valid'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='exhaustive',
        )

        result = agent.run_sync('test invalid first valid second')

        # Verify the result came from the second output tool (first was invalid)
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'

        # Verify both output tools were called
        assert sorted(output_tools_called) == ['first', 'second']

        # Verify we got appropriate messages
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test invalid first valid second', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='first_output',
                            args={'value': 'invalid'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                        ToolCallPart(
                            tool_name='second_output', args={'value': 'valid'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                    ],
                    usage=RequestUsage(input_tokens=55, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content='First output validation failed',
                            tool_name='first_output',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                            outcome='retried',
                            retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        ),
                        ToolReturnPart(
                            tool_name='second_output',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_strategy_valid_first_invalid_second_output(self):
        """Test that exhaustive strategy uses the first valid output even when the second is invalid."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            """Process first output - will be valid."""
            output_tools_called.append('first')
            return output

        def process_second(output: OutputType) -> OutputType:
            """Process second output - will be invalid."""
            output_tools_called.append('second')
            raise ModelRetry('Second output validation failed')

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', {'value': 'invalid'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='exhaustive',
            retries={'output': 0},  # No retries - model must succeed first try
        )

        result = agent.run_sync('test valid first invalid second')

        # Verify the result came from the first output tool (second was invalid, but we ignore it)
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'

        # Verify both output tools were called
        assert sorted(output_tools_called) == ['first', 'second']

        # Verify we got appropriate messages
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test valid first invalid second', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='first_output', args={'value': 'valid'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='second_output',
                            args={'value': 'invalid'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=55, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='first_output',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            tool_name='second_output',
                            content='Output tool not used - output function execution failed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_strategy_with_tool_retry_and_final_result(self):
        """Test that exhaustive strategy doesn't increment retries when `final_result` exists and `ToolRetryError` occurs."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            """Process first output - will be valid."""
            output_tools_called.append('first')
            return output

        def process_second(output: OutputType) -> OutputType:
            """Process second output - will raise ModelRetry."""
            output_tools_called.append('second')
            raise ModelRetry('Second output validation failed')

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', {'value': 'invalid'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='exhaustive',
            retries={'output': 1},  # Allow 1 retry so `ToolRetryError` is raised
        )

        result = agent.run_sync('test exhaustive with tool retry')

        # Verify the result came from the first output tool
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'

        # Verify both output tools were called
        assert sorted(output_tools_called) == ['first', 'second']

        # Verify we got appropriate messages
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test exhaustive with tool retry', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='first_output', args={'value': 'valid'}, tool_call_id=IsStr(), tool_kind='output'
                        ),
                        ToolCallPart(
                            tool_name='second_output',
                            args={'value': 'invalid'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=55, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='first_output',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                        ),
                        ToolReturnPart(
                            content='Second output validation failed',
                            tool_name='second_output',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsNow(tz=UTC),
                            outcome='retried',
                            retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_raises_unexpected_model_behavior(self):
        """Test that exhaustive strategy raises `UnexpectedModelBehavior` when all outputs have validation errors."""

        def process_output(output: OutputType) -> OutputType:  # pragma: no cover
            """A tool that should not be called."""
            assert False

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    # Missing 'value' field will cause validation error
                    ToolCallPart('output_tool', {'invalid_field': 'invalid'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_output, name='output_tool'),
            ],
            end_strategy='exhaustive',
        )

        with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(1\)'):
            agent.run_sync('test')

    def test_exhaustive_skips_output_tool_exceeding_retries_on_validation(self):
        """Exhaustive strategy skips an output tool that exceeds its per-tool retry limit during validation,
        when another output tool already produced a valid result."""

        def process_first(output: OutputType) -> OutputType:
            return output

        def process_second(output: OutputType) -> OutputType:  # pragma: no cover
            assert False

        call_count = 0

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal call_count
            call_count += 1
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    # First tool gets valid args, second gets invalid args
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', {'invalid': 'bad'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output', max_retries=0),
            ],
            end_strategy='exhaustive',
        )

        # First tool succeeds, second fails validation and exceeds max_retries=0
        # The run should succeed with the first tool's result
        result = agent.run_sync('test')
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'

    def test_exhaustive_skips_output_tool_exceeding_retries_on_execution(self):
        """Exhaustive strategy skips an output tool that exceeds its per-tool retry limit during execution,
        when another output tool already produced a valid result."""

        def process_first(output: OutputType) -> OutputType:
            return output

        def process_second(ctx: RunContext, value: str) -> str:
            raise ModelRetry('always fails')

        call_count = 0

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal call_count
            call_count += 1
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', '{"value": "hello"}'),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output', max_retries=0),
            ],
            end_strategy='exhaustive',
        )

        # First tool succeeds, second passes validation but fails execution and exceeds max_retries=0
        # The run should succeed with the first tool's result
        result = agent.run_sync('test')
        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'

    def test_multiple_final_result_are_validated_correctly(self):
        """Tests that if multiple final results are returned, but one fails validation, the other is used."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('final_result', {'bad_value': 'first'}, tool_call_id='first'),
                    ToolCallPart('final_result', {'value': 'second'}, tool_call_id='second'),
                ],
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='early')
        result = agent.run_sync('test multiple final results')

        # Verify the result came from the second final tool
        assert result.output.value == 'second'

        # Verify we got appropriate tool returns
        assert result.new_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test multiple final results', timestamp=IsNow(tz=UTC))],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args={'bad_value': 'first'},
                            tool_call_id='first',
                            tool_kind='output',
                        ),
                        ToolCallPart(
                            tool_name='final_result',
                            args={'value': 'second'},
                            tool_call_id='second',
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=54, output_tokens=10),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content=[
                                {
                                    'type': 'missing',
                                    'loc': ['value'],
                                    'msg': 'Field required',
                                    'input': {'bad_value': 'first'},
                                },
                            ],
                            tool_name='final_result',
                            tool_call_id='first',
                            tool_kind='output',
                            timestamp=IsDatetime(),
                            outcome='retried',
                            retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            timestamp=IsNow(tz=UTC),
                            tool_kind='output',
                            tool_call_id='second',
                        ),
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_strategy_second_output_schema_validation_fails(self):
        """Test exhaustive strategy when first output succeeds and second fails schema validation."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            output_tools_called.append('first')
            return output

        def process_second(output: OutputTypeWithCount) -> OutputTypeWithCount:  # pragma: no cover
            output_tools_called.append('second')
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', {'value': 'invalid', 'count': 'not_an_int'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='exhaustive',
        )

        result = agent.run_sync('test exhaustive with schema validation failure')

        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'
        assert output_tools_called == ['first']

    def test_exhaustive_strategy_second_output_max_retries_exceeded(self):
        """Test exhaustive strategy when first output succeeds and second exceeds max retries."""
        output_tools_called: list[str] = []

        def process_first(output: OutputType) -> OutputType:
            output_tools_called.append('first')
            return output

        def process_second(output: OutputTypeWithCount) -> OutputTypeWithCount:  # pragma: no cover
            output_tools_called.append('second')
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', {'value': 'invalid', 'count': 'not_an_int'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='exhaustive',
            retries={'output': 0},
        )

        result = agent.run_sync('test exhaustive with max retries exceeded')

        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'
        assert output_tools_called == ['first']

    def test_early_strategy_second_output_max_retries_exceeded(self):
        """Test early strategy when first output succeeds and second exceeds max retries."""

        def process_first(output: OutputType) -> OutputType:
            return output

        def process_second(output: OutputTypeWithCount) -> OutputTypeWithCount:  # pragma: no cover
            return output

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'valid'}),
                    ToolCallPart('second_output', {'value': 'invalid', 'count': 'not_an_int'}),
                ],
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(process_first, name='first_output'),
                ToolOutput(process_second, name='second_output'),
            ],
            end_strategy='early',
            retries={'output': 0},
        )

        result = agent.run_sync('test early with max retries exceeded')

        assert isinstance(result.output, OutputType)
        assert result.output.value == 'valid'

    def test_graceful_function_tool_retry_suppresses_output(self):
        """Retry-wins: a function-tool `ModelRetry` suppresses the output result under `graceful`."""
        rounds: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            if not rounds:
                rounds.append('first')
                return ModelResponse(
                    parts=[
                        ToolCallPart('flaky_tool', {'x': 1}),
                        ToolCallPart('final_result', {'value': 'premature'}),
                    ]
                )
            rounds.append('second')
            return ModelResponse(parts=[ToolCallPart('final_result', {'value': 'corrected'})])

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='graceful')

        @agent.tool_plain
        def flaky_tool(x: int) -> int:
            if len(rounds) == 1:
                raise ModelRetry('not yet')
            return x  # pragma: no cover

        result = agent.run_sync('test')
        # The first round's output was suppressed so the model could address the retry.
        assert result.output.value == 'corrected'
        assert rounds == ['first', 'second']
        # The function-tool retry appears before the suppressed output's rewritten return part.
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='flaky_tool',
                            args={'x': 1},
                            tool_call_id=IsStr(),
                        ),
                        ToolCallPart(
                            tool_name='final_result',
                            args={'value': 'premature'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=51, output_tokens=9),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content='not yet',
                            tool_name='flaky_tool',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                            outcome='retried',
                            retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Output not used as the final result - addressing tool retries from this round first.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsDatetime(),
                        ),
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args={'value': 'corrected'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(input_tokens=72, output_tokens=14),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_exhaustive_function_tool_retry_suppresses_output(self):
        """Retry-wins also applies under `exhaustive`."""
        rounds: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            if not rounds:
                rounds.append('first')
                return ModelResponse(
                    parts=[
                        ToolCallPart('flaky_tool', {'x': 1}),
                        ToolCallPart('final_result', {'value': 'premature'}),
                    ]
                )
            rounds.append('second')
            return ModelResponse(parts=[ToolCallPart('final_result', {'value': 'corrected'})])

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='exhaustive')

        @agent.tool_plain
        def flaky_tool(x: int) -> int:
            if len(rounds) == 1:
                raise ModelRetry('not yet')
            return x  # pragma: no cover

        result = agent.run_sync('test')
        assert result.output.value == 'corrected'
        assert rounds == ['first', 'second']
        assert result.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[UserPromptPart(content='test', timestamp=IsDatetime())],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='flaky_tool',
                            args={'x': 1},
                            tool_call_id=IsStr(),
                        ),
                        ToolCallPart(
                            tool_name='final_result',
                            args={'value': 'premature'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        ),
                    ],
                    usage=RequestUsage(input_tokens=51, output_tokens=9),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content='not yet',
                            tool_name='flaky_tool',
                            tool_call_id=IsStr(),
                            timestamp=IsDatetime(),
                            outcome='retried',
                            retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        ),
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Output not used as the final result - addressing tool retries from this round first.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsDatetime(),
                        ),
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name='final_result',
                            args={'value': 'corrected'},
                            tool_call_id=IsStr(),
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(input_tokens=72, output_tokens=14),
                    model_name='function:return_model:',
                    model_id='function:function:return_model:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='final_result',
                            content='Final result processed.',
                            tool_call_id=IsStr(),
                            tool_kind='output',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )

    def test_early_function_tool_retry_does_not_suppress_output(self):
        """Under `early`, a successful output ends the run and function tools never run, so there's
        no retry to suppress it."""
        called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('flaky_tool', {'x': 1}),
                    ToolCallPart('final_result', {'value': 'kept'}),
                ]
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='early')

        @agent.tool_plain
        def flaky_tool(x: int) -> int:  # pragma: no cover
            called.append('flaky_tool')
            raise ModelRetry('not yet')

        result = agent.run_sync('test')
        assert result.output.value == 'kept'
        assert called == []

    def test_unknown_tool_retry_does_not_suppress_output(self):
        """An unknown/hallucinated tool's retry doesn't trigger retry-wins; the output still wins."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('hallucinated_tool', {'x': 1}),
                    ToolCallPart('final_result', {'value': 'kept'}),
                ]
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='graceful')

        result = agent.run_sync('test')
        assert result.output.value == 'kept'

    def test_graceful_runs_function_tools_before_output(self):
        """Function tools the model emitted before an output tool complete before it validates."""
        events: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('tool_a', {}),
                    ToolCallPart('tool_b', {}),
                    ToolCallPart('final_result', {'value': 'done'}),
                ]
            )

        agent = Agent(FunctionModel(return_model), output_type=OutputType, end_strategy='graceful')

        @agent.tool_plain
        def tool_a() -> str:
            events.append('tool_a')
            return 'a'

        @agent.tool_plain
        def tool_b() -> str:
            events.append('tool_b')
            return 'b'

        @agent.output_validator
        def check(data: OutputType) -> OutputType:
            # Both function tools have run by the time the output is validated.
            assert sorted(events) == ['tool_a', 'tool_b']
            return data

        result = agent.run_sync('call tool A and B before the final result')
        assert result.output.value == 'done'

    def test_sequential_tool_is_a_per_tool_barrier(self):
        """A `sequential=True` tool runs alone; other tools parallelize around it."""
        active = 0
        barrier_ran_alone = True

        def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('parallel_a', {}),
                        ToolCallPart('parallel_b', {}),
                        ToolCallPart('barrier', {}),
                        ToolCallPart('parallel_c', {}),
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(return_model))

        async def track(name: str) -> str:
            nonlocal active
            active += 1
            await asyncio.sleep(0.02)
            active -= 1
            return name

        @agent.tool_plain
        async def parallel_a() -> str:
            return await track('a')

        @agent.tool_plain
        async def parallel_b() -> str:
            return await track('b')

        @agent.tool_plain(sequential=True)
        async def barrier() -> str:
            nonlocal barrier_ran_alone
            # No other tool should be in-flight while the barrier runs.
            if active != 0:
                barrier_ran_alone = False  # pragma: no cover
            await asyncio.sleep(0.02)
            return 'barrier'

        @agent.tool_plain
        async def parallel_c() -> str:
            return await track('c')

        agent.run_sync('test')
        assert barrier_ran_alone

    def test_exhaustive_tool_output_sequential_barrier(self):
        """`ToolOutput(sequential=True)` makes the output a barrier: function tools emitted before
        it complete before it runs, even under `exhaustive`'s parallel-by-default execution."""
        events: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('tool_a', {}),
                    ToolCallPart('do_output', {'value': 'done'}),
                ]
            )

        def do_output(output: OutputType) -> OutputType:
            events.append('output')
            return output

        agent = Agent(
            FunctionModel(return_model),
            output_type=ToolOutput(do_output, name='do_output', sequential=True),
            end_strategy='exhaustive',
        )

        @agent.tool_plain
        async def tool_a() -> str:
            await asyncio.sleep(0.02)
            events.append('tool_a')
            return 'a'

        result = agent.run_sync('test')
        assert result.output.value == 'done'
        # The barrier output ran only after the preceding function tool completed.
        assert events == ['tool_a', 'output']

    def test_early_runs_function_tools_when_all_outputs_fail(self):
        """Under `early`, if every output tool fails, function tools run so the model can correct."""
        called: list[str] = []
        rounds = 0

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal rounds
            assert info.output_tools is not None
            rounds += 1
            if rounds == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart('regular_tool', {'x': 1}),
                        ToolCallPart('bad_output', {'value': 'x'}),
                    ]
                )
            return ModelResponse(parts=[ToolCallPart('bad_output', {'value': 'ok'})])

        def bad_output(output: OutputType) -> OutputType:
            if output.value == 'x':
                raise ModelRetry('bad')
            return output

        agent = Agent(
            FunctionModel(return_model),
            output_type=ToolOutput(bad_output, name='bad_output'),
            end_strategy='early',
        )

        @agent.tool_plain
        def regular_tool(x: int) -> int:
            called.append('regular_tool')
            return x

        result = agent.run_sync('test')
        assert result.output.value == 'ok'
        # The first-round output failed, so the function tool ran rather than being skipped.
        assert called == ['regular_tool']

    def test_exhaustive_tool_exception_captures_partial_request(self):
        """Under `exhaustive`, a tool raising mid-batch still surfaces completed tool returns in the
        partial `state='interrupted'` request."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart('good_tool', {'x': 1}, tool_call_id='call_good'),
                    ToolCallPart('bad_tool', {'x': 2}, tool_call_id='call_bad'),
                ]
            )

        agent = Agent(FunctionModel(return_model), end_strategy='exhaustive')

        @agent.tool_plain(sequential=True)
        def good_tool(x: int) -> ToolReturn:
            return ToolReturn(return_value=x * 10, content='extra context')

        @agent.tool_plain(sequential=True)
        def bad_tool(x: int) -> int:
            raise RuntimeError('tool-failure')

        with capture_run_messages() as messages:
            with pytest.raises(RuntimeError, match='tool-failure'):
                agent.run_sync('test')

        interrupted = message(messages, ModelRequest, index=-1)
        assert interrupted.state == 'interrupted'
        # The completed tool's return part and its user-content part both surface.
        assert interrupted.parts == snapshot(
            [
                ToolReturnPart(
                    tool_name='good_tool',
                    content=10,
                    tool_call_id='call_good',
                    timestamp=IsDatetime(),
                ),
                UserPromptPart(content='extra context', timestamp=IsDatetime()),
            ]
        )

    def test_exhaustive_function_tool_user_content(self):
        """Under `exhaustive`, a function tool's `ToolReturn` content surfaces as a `UserPromptPart`."""

        def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('ctx_tool', {})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(return_model), end_strategy='exhaustive')

        @agent.tool_plain
        def ctx_tool() -> ToolReturn:
            return ToolReturn(return_value='ok', content='extra context for the model')

        result = agent.run_sync('test')
        assert result.output == 'done'
        assert any(
            isinstance(part, UserPromptPart) and part.content == 'extra context for the model'
            for message in result.all_messages()
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        assert result.all_messages()[2].parts == snapshot(
            [
                ToolReturnPart(
                    tool_name='ctx_tool',
                    content='ok',
                    tool_call_id=IsStr(),
                    timestamp=IsDatetime(),
                ),
                UserPromptPart(content='extra context for the model', timestamp=IsDatetime()),
            ]
        )

    def test_exhaustive_approval_required_then_resume(self):
        """Under `exhaustive`, a tool raising `ApprovalRequired` defers; resuming with an approval
        runs it through the normal pipeline."""
        from pydantic_ai.exceptions import ApprovalRequired

        def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if any(isinstance(p, ToolReturnPart) for m in messages for p in m.parts):
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=[ToolCallPart('needs_approval', {}, tool_call_id='appr')])

        agent = Agent(FunctionModel(return_model), end_strategy='exhaustive', output_type=[str, DeferredToolRequests])

        approved = False

        @agent.tool_plain
        def needs_approval() -> str:
            if not approved:
                raise ApprovalRequired()
            return 'approved-result'

        result = agent.run_sync('test')
        assert isinstance(result.output, DeferredToolRequests)
        assert result.output.approvals == snapshot(
            [ToolCallPart(tool_name='needs_approval', args={}, tool_call_id='appr')]
        )

        approved = True
        results = DeferredToolResults()
        results.approvals['appr'] = True
        result2 = agent.run_sync(message_history=result.all_messages(), deferred_tool_results=results)
        assert result2.output == 'done'

    def test_early_no_function_tools_all_outputs_fail(self):
        """Under `early` with no function tools, a failing output simply retries on the next round."""
        rounds = 0

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal rounds
            assert info.output_tools is not None
            rounds += 1
            value = 'bad' if rounds == 1 else 'ok'
            return ModelResponse(parts=[ToolCallPart('only_output', {'value': value})])

        def only_output(output: OutputType) -> OutputType:
            if output.value == 'bad':
                raise ModelRetry('try again')
            return output

        agent = Agent(
            FunctionModel(return_model),
            output_type=ToolOutput(only_output, name='only_output'),
            end_strategy='early',
        )

        result = agent.run_sync('test')
        assert result.output.value == 'ok'
        assert rounds == 2

    def test_early_multiple_outputs_and_function_tools(self):
        """Early with several output tools (first wins, rest skipped) and function tools (stubbed)."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('first_output', {'value': 'a'}),
                    ToolCallPart('second_output', {'value': 'b'}),
                    ToolCallPart('regular_tool', {'x': 1}),
                ]
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(OutputType, name='first_output'),
                ToolOutput(OutputType, name='second_output'),
            ],
            end_strategy='early',
        )

        @agent.tool_plain
        def regular_tool(x: int) -> int:  # pragma: no cover
            return x

        result = agent.run_sync('test')
        assert result.output.value == 'a'

    def test_graceful_interleaved_outputs_and_function_tools(self):
        """Graceful walk with outputs and function tools interleaved across emission order."""
        called: list[str] = []

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            assert info.output_tools is not None
            return ModelResponse(
                parts=[
                    ToolCallPart('tool_a', {}),
                    ToolCallPart('first_output', {'value': 'a'}),
                    ToolCallPart('tool_b', {}),
                    ToolCallPart('second_output', {'value': 'b'}),
                ]
            )

        agent = Agent(
            FunctionModel(return_model),
            output_type=[
                ToolOutput(OutputType, name='first_output'),
                ToolOutput(OutputType, name='second_output'),
            ],
            end_strategy='graceful',
        )

        @agent.tool_plain
        def tool_a() -> str:
            called.append('tool_a')
            return 'a'

        @agent.tool_plain
        def tool_b() -> str:
            called.append('tool_b')
            return 'b'

        result = agent.run_sync('test')
        assert result.output.value == 'a'
        assert sorted(called) == ['tool_a', 'tool_b']

    def test_exhaustive_call_deferred(self):
        """Under `exhaustive`, a tool raising `CallDeferred` is collected as an external deferred call."""

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('slow_tool', {}, tool_call_id='slow')])

        agent = Agent(FunctionModel(return_model), end_strategy='exhaustive', output_type=[str, DeferredToolRequests])

        @agent.tool_plain
        def slow_tool() -> str:
            raise CallDeferred

        result = agent.run_sync('test')
        assert isinstance(result.output, DeferredToolRequests)
        assert result.output.calls == snapshot([ToolCallPart(tool_name='slow_tool', args={}, tool_call_id='slow')])

    async def test_exhaustive_outer_cancellation_cancels_pending_tools(self):
        """Outer cancellation during `exhaustive` parallel execution cancels still-pending tool tasks."""
        first_done = asyncio.Event()
        pending_started = asyncio.Event()
        pending_cancelled = asyncio.Event()

        def return_model(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='fast_tool'),
                    ToolCallPart(tool_name='slow_tool'),
                ]
            )

        agent = Agent(FunctionModel(return_model), end_strategy='exhaustive')

        @agent.tool_plain
        async def fast_tool() -> str:
            first_done.set()
            return 'done'

        @agent.tool_plain
        async def slow_tool() -> str:
            pending_started.set()
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                pending_cancelled.set()
                raise
            return 'done'  # pragma: no cover

        task = asyncio.create_task(agent.run('test'))
        await asyncio.wait_for(first_done.wait(), timeout=READINESS_WAIT_TIMEOUT)
        await asyncio.wait_for(pending_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert pending_cancelled.is_set()

    async def test_exhaustive_parallel_ordered_events(self):
        """Under `parallel_ordered_events`, exhaustive emits function-tool result events in emission
        order even though tasks complete out of order (needed for `DBOSAgent` replay determinism)."""

        def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart(tool_name='slow_first'), ToolCallPart(tool_name='fast_second')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(return_model), end_strategy='exhaustive')

        @agent.tool_plain
        async def slow_first() -> str:
            await asyncio.sleep(0.03)
            return 'slow'

        @agent.tool_plain
        async def fast_second() -> str:
            return 'fast'

        result_order: list[str | None] = []
        with agent.parallel_tool_call_execution_mode('parallel_ordered_events'):
            async with agent.iter('test') as run:
                async for node in run:
                    if Agent.is_call_tools_node(node):
                        async with node.stream(run.ctx) as event_stream:
                            async for event in event_stream:
                                if isinstance(event, FunctionToolResultEvent):
                                    result_order.append(event.part.tool_name)

        # `fast_second` completes first, but events are emitted in emission order.
        assert result_order == ['slow_first', 'fast_second']

    # NOTE: When changing tests in this class:
    # 1. Follow the existing order
    # 2. Update tests in `tests/test_streaming.py::TestMultipleToolCalls` as well


async def test_model_settings_override() -> None:
    def return_settings(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(to_json(info.model_settings).decode())])

    my_agent = Agent(FunctionModel(return_settings))
    assert (await my_agent.run('Hello')).output == IsJson(None)
    assert (await my_agent.run('Hello', model_settings={'temperature': 0.5})).output == IsJson({'temperature': 0.5})

    my_agent = Agent(FunctionModel(return_settings), model_settings={'temperature': 0.1})
    assert (await my_agent.run('Hello')).output == IsJson({'temperature': 0.1})
    assert (await my_agent.run('Hello', model_settings={'temperature': 0.5})).output == IsJson({'temperature': 0.5})


async def test_empty_text_part():
    def return_empty_text(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"response": ["foo", "bar"]}'
        return ModelResponse(
            parts=[
                TextPart(''),
                ToolCallPart(info.output_tools[0].name, args_json),
            ],
        )

    agent = Agent(FunctionModel(return_empty_text), output_type=tuple[str, str])

    result = await agent.run('Hello')
    assert result.output == ('foo', 'bar')


def test_heterogeneous_responses_non_streaming() -> None:
    """Indicates that tool calls are prioritized over text in heterogeneous responses."""

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        parts: list[ModelResponsePart] = []
        if len(messages) == 1:
            parts = [TextPart(content='foo'), ToolCallPart('get_location', {'loc_name': 'London'})]
        else:
            parts = [TextPart(content='final response')]
        return ModelResponse(parts=parts)

    agent = Agent(FunctionModel(return_model))

    @agent.tool_plain
    async def get_location(loc_name: str) -> str:
        if loc_name == 'London':
            return json.dumps({'lat': 51, 'lng': 0})
        else:
            raise ModelRetry('Wrong location, please try again')  # pragma: no cover

    result = agent.run_sync('Hello')
    assert result.output == 'final response'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='foo'),
                    ToolCallPart(tool_name='get_location', args={'loc_name': 'London'}, tool_call_id=IsStr()),
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=6),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_location',
                        content='{"lat": 51, "lng": 0}',
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='final response')],
                usage=RequestUsage(input_tokens=56, output_tokens=8),
                model_name='function:return_model:',
                model_id='function:function:return_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_nested_capture_run_messages() -> None:
    """Each `capture_run_messages` context captures the runs for which it is the innermost active context.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/1568.
    """
    agent1 = Agent('test')
    agent2 = Agent(TestModel(custom_output_text='inner result'))

    with capture_run_messages() as messages1:
        assert messages1 == []
        res1 = agent1.run_sync('Hi Bro')
        assert res1.output == 'success (no tool calls)'

        with capture_run_messages() as messages2:
            # A nested context starts empty and captures only its own run.
            assert messages2 == []
            assert messages1 is not messages2
            res2 = agent2.run_sync('Hello')
            assert res2.output == 'inner result'

    # The outer context still holds only the run(s) it captured before nesting.
    assert messages1 == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hi Bro', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=52, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    # The inner context holds only the nested run.
    assert messages2 == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='inner result')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert messages1 != messages2


def test_nested_capture_run_messages_in_tool() -> None:
    """A nested agent run wrapped in its own `capture_run_messages` (e.g. inside a tool) is captured
    independently of the outer run, even when the inner run raises.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/1568.
    """

    def raise_unexpected(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise UnexpectedModelBehavior('boom')

    agent_outer = Agent('test')
    agent_inner = Agent(FunctionModel(raise_unexpected))

    captured_inner: list[ModelMessage] | None = None

    @agent_outer.tool_plain
    async def call_inner(x: str) -> str:
        nonlocal captured_inner
        with capture_run_messages() as inner_messages:
            captured_inner = inner_messages
            result = await agent_inner.run(x)
            return result.output  # pragma: no cover

    with capture_run_messages() as outer_messages:
        with pytest.raises(UnexpectedModelBehavior):
            agent_outer.run_sync('foobar')

    # The inner context captured the inner run's request even though it raised...
    assert captured_inner is not None
    assert any(isinstance(m, ModelRequest) for m in captured_inner)
    # ...and it is a distinct list from the outer capture.
    assert captured_inner is not outer_messages
    # The outer context captured the outer run up to the tool call that triggered the failing inner run.
    assert any(
        isinstance(m, ModelResponse) and any(isinstance(p, ToolCallPart) for p in m.parts) for m in outer_messages
    )


def test_sequential_capture_run_messages() -> None:
    """Sequential (non-nested) `capture_run_messages` contexts each capture their own run."""
    agent = Agent('test')

    with capture_run_messages() as messages1:
        agent.run_sync('First')

    with capture_run_messages() as messages2:
        agent.run_sync('Second')

    assert messages1 is not messages2
    first_prompt = messages1[0]
    second_prompt = messages2[0]
    assert isinstance(first_prompt, ModelRequest)
    assert isinstance(second_prompt, ModelRequest)
    assert first_prompt.parts[0] == snapshot(UserPromptPart(content='First', timestamp=IsNow(tz=UTC)))
    assert second_prompt.parts[0] == snapshot(UserPromptPart(content='Second', timestamp=IsNow(tz=UTC)))


def test_double_capture_run_messages() -> None:
    agent = Agent('test')

    with capture_run_messages() as messages:
        assert messages == []
        result = agent.run_sync('Hello')
        assert result.output == 'success (no tool calls)'
        result2 = agent.run_sync('Hello 2')
        assert result2.output == 'success (no tool calls)'
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_capture_run_messages_with_user_exception_does_not_contain_internal_errors() -> None:
    """Test that user exceptions within capture_run_messages context have clean stack traces."""
    agent = Agent('test')

    try:
        with capture_run_messages():
            agent.run_sync('Hello')
            raise ZeroDivisionError('division by zero')
    except Exception as e:
        assert e.__context__ is None


async def test_tool_exception_captures_partial_request() -> None:
    """When one tool raises mid-loop, completed tool returns are captured in a
    `ModelRequest` with `state='interrupted'` so `capture_run_messages` reflects
    the partial state.
    """

    def llm(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='good_tool', args='{"x": 1}', tool_call_id='call_good'),
                ToolCallPart(tool_name='bad_tool', args='{"x": 2}', tool_call_id='call_bad'),
            ]
        )

    agent = Agent(FunctionModel(function=llm))

    # `sequential=True` makes tool execution deterministic: good_tool runs and
    # completes before bad_tool raises, so the captured partial reliably includes
    # good_tool's return.
    @agent.tool_plain(sequential=True)
    def good_tool(x: int) -> int:
        return x * 10

    @agent.tool_plain(sequential=True)
    def bad_tool(x: int) -> int:
        raise RuntimeError('tool-failure')

    with capture_run_messages() as messages:
        with pytest.raises(RuntimeError, match='tool-failure'):
            await agent.run('Hello')

    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='good_tool', args='{"x": 1}', tool_call_id='call_good'),
                    ToolCallPart(tool_name='bad_tool', args='{"x": 2}', tool_call_id='call_bad'),
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=8),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='good_tool',
                        content=10,
                        tool_call_id='call_good',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                state='interrupted',
            ),
        ]
    )


async def test_tool_execution_cancellation_captures_partial_request() -> None:
    """Cancellation mid-tool-execution captures the completed tool returns as a partial
    `ModelRequest` with `state='interrupted'`.
    """
    first_done = asyncio.Event()
    never = asyncio.Event()

    def llm(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='fast_tool', args='{"x": 1}', tool_call_id='call_fast'),
                ToolCallPart(tool_name='slow_tool', args='{"x": 2}', tool_call_id='call_slow'),
            ]
        )

    agent = Agent(FunctionModel(function=llm))

    @agent.tool_plain
    async def fast_tool(x: int) -> int:
        first_done.set()
        return x * 10

    @agent.tool_plain
    async def slow_tool(x: int) -> int:
        await never.wait()
        return x  # pragma: no cover

    captured: list[ModelMessage] = []

    async def consume() -> None:
        nonlocal captured
        with capture_run_messages() as messages:
            try:
                await agent.run('Hello')
            finally:
                captured = list(messages)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(first_done.wait(), timeout=READINESS_WAIT_TIMEOUT)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    partial_requests = [m for m in captured if isinstance(m, ModelRequest) and m.state == 'interrupted']
    assert len(partial_requests) == 1
    parts = partial_requests[0].parts
    assert any(isinstance(p, ToolReturnPart) and p.tool_name == 'fast_tool' and p.content == 10 for p in parts)


def test_dynamic_false_no_reevaluate():
    """When dynamic is false (default), the system prompt is not reevaluated
    i.e: SystemPromptPart(
            content="A",       <--- Remains the same when `message_history` is passed.
    )
    """
    agent = Agent('test', system_prompt='Foobar')

    dynamic_value = 'A'

    @agent.system_prompt
    async def func() -> str:
        return dynamic_value

    res = agent.run_sync('Hello')

    assert res.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    SystemPromptPart(content=dynamic_value, timestamp=IsNow(tz=UTC)),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                kind='request',
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=53, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                kind='response',
                conversation_id=IsStr(),
            ),
        ]
    )

    dynamic_value = 'B'

    res_two = agent.run_sync('World', message_history=res.all_messages())

    assert res_two.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    SystemPromptPart(
                        content='A',  # Remains the same
                        timestamp=IsNow(tz=UTC),
                    ),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                kind='request',
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=53, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                kind='response',
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='World', timestamp=IsNow(tz=UTC), part_kind='user-prompt')],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                kind='request',
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=54, output_tokens=8),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                kind='response',
                conversation_id=IsStr(),
            ),
        ]
    )

    assert res_two.new_messages() == res_two.all_messages()[-2:]


def test_dynamic_true_reevaluate_system_prompt():
    """When dynamic is true, the system prompt is reevaluated
    i.e: SystemPromptPart(
            content="B",       <--- Updated value
    )
    """
    agent = Agent('test', system_prompt='Foobar')

    dynamic_value = 'A'

    @agent.system_prompt(dynamic=True)
    async def func():
        return dynamic_value

    res = agent.run_sync('Hello')

    assert res.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    SystemPromptPart(
                        content=dynamic_value,
                        dynamic_ref=func.__qualname__,
                        timestamp=IsNow(tz=UTC),
                    ),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                kind='request',
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=53, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                kind='response',
                conversation_id=IsStr(),
            ),
        ]
    )

    dynamic_value = 'B'

    res_two = agent.run_sync('World', message_history=res.all_messages())

    assert res_two.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    SystemPromptPart(content='Foobar', timestamp=IsNow(tz=UTC)),
                    SystemPromptPart(
                        content='B',
                        dynamic_ref=func.__qualname__,
                        timestamp=IsNow(tz=UTC),
                    ),
                    UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                kind='request',
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=53, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                kind='response',
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[UserPromptPart(content='World', timestamp=IsNow(tz=UTC), part_kind='user-prompt')],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                kind='request',
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=54, output_tokens=8),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                kind='response',
                conversation_id=IsStr(),
            ),
        ]
    )

    assert res_two.new_messages() == res_two.all_messages()[-2:]


def test_dynamic_system_prompt_does_not_mutate_caller_message_history():
    """Test that dynamic system-prompt re-evaluation does not rewrite caller-owned history objects."""
    agent = Agent('test', system_prompt='Foobar')

    dynamic_value = 'A'

    @agent.system_prompt(dynamic=True)
    async def dynamic_func() -> str:
        return dynamic_value

    res_one = agent.run_sync('Hello')
    history = res_one.all_messages()
    caller_requests = [(msg, msg.parts) for msg in history if isinstance(msg, ModelRequest)]

    dynamic_value = 'B'
    res_two = agent.run_sync('World', message_history=history)

    # The re-evaluated value still reaches the run's own messages.
    assert [
        part.content
        for msg in res_two.all_messages()
        for part in msg.parts
        if isinstance(part, SystemPromptPart) and part.dynamic_ref is not None
    ] == ['B']

    # The caller's history objects are left untouched.
    assert [
        part.content
        for _, parts in caller_requests
        for part in parts
        if isinstance(part, SystemPromptPart) and part.dynamic_ref is not None
    ] == ['A']
    for msg, parts in caller_requests:
        assert msg.parts is parts


async def test_concurrent_runs_sharing_history_isolate_dynamic_system_prompts():
    """Test that concurrent runs sharing one history list do not leak dynamic system prompts into each other."""
    agent = Agent('test', system_prompt='Foobar')

    counter = [0]

    @agent.system_prompt(dynamic=True)
    async def dynamic_func() -> str:
        counter[0] += 1
        return f'D{counter[0]}'

    res_one = await agent.run('Hello')
    history = res_one.all_messages()
    caller_requests = [(msg, msg.parts) for msg in history if isinstance(msg, ModelRequest)]

    results = await asyncio.gather(
        agent.run('A', message_history=history),
        agent.run('B', message_history=history),
    )

    # Each run re-evaluated to its own fresh value.
    assert sorted(
        part.content
        for result in results
        for msg in result.all_messages()
        for part in msg.parts
        if isinstance(part, SystemPromptPart) and part.dynamic_ref is not None
    ) == ['D2', 'D3']

    # The shared history objects are left untouched.
    assert [
        part.content
        for _, parts in caller_requests
        for part in parts
        if isinstance(part, SystemPromptPart) and part.dynamic_ref is not None
    ] == ['D1']
    for msg, parts in caller_requests:
        assert msg.parts is parts


def test_dynamic_system_prompt_no_changes():
    """Test coverage for _reevaluate_dynamic_prompts branch where no parts are changed
    and the messages loop continues after replacement of parts.
    """
    agent = Agent('test')

    @agent.system_prompt(dynamic=True)
    async def dynamic_func() -> str:
        return 'Dynamic'

    result1 = agent.run_sync('Hello')

    # Create ModelRequest with non-dynamic SystemPromptPart (no dynamic_ref)
    manual_request = ModelRequest(parts=[SystemPromptPart(content='Static'), UserPromptPart(content='Manual')])

    # Mix dynamic and non-dynamic messages to trigger branch coverage
    result2 = agent.run_sync('Second call', message_history=result1.all_messages() + [manual_request])

    assert result2.output == 'success (no tool calls)'


def test_dynamic_system_prompt_none_return():
    """Test dynamic system prompts with None return values."""
    agent = Agent('test')

    dynamic_values = [None, 'DYNAMIC']

    @agent.system_prompt(dynamic=True)
    def dynamic_sys() -> str | None:
        return dynamic_values.pop(0)

    with capture_run_messages() as base_messages:
        agent.run_sync('Hi', model=TestModel(custom_output_text='baseline'))

    base_req = message(base_messages, ModelRequest)
    sys_texts = [p.content for p in base_req.parts if isinstance(p, SystemPromptPart)]
    # The None value should have a '' placeholder due to keeping a reference to the dynamic prompt
    assert '' in sys_texts
    assert 'DYNAMIC' not in sys_texts

    # Run a second time to capture the updated system prompt
    with capture_run_messages() as messages:
        agent.run_sync('Hi', model=TestModel(custom_output_text='baseline'))

    req = message(messages, ModelRequest)
    sys_texts = [p.content for p in req.parts if isinstance(p, SystemPromptPart)]
    # The None value should have a '' placeholder due to keep a reference to the dynamic prompt
    assert '' not in sys_texts
    assert 'DYNAMIC' in sys_texts


def test_system_prompt_none_return_are_omitted():
    """Test dynamic system prompts with None return values."""
    agent = Agent('test', system_prompt='STATIC')

    @agent.system_prompt
    def dynamic_sys() -> str | None:
        return None

    with capture_run_messages() as base_messages:
        agent.run_sync('Hi', model=TestModel(custom_output_text='baseline'))

    base_req = message(base_messages, ModelRequest)
    sys_texts = [p.content for p in base_req.parts if isinstance(p, SystemPromptPart)]
    # The None value should be omitted
    assert 'STATIC' in sys_texts
    assert '' not in sys_texts


def test_capture_run_messages_tool_agent() -> None:
    agent_outer = Agent('test')
    agent_inner = Agent(TestModel(custom_output_text='inner agent result'))

    @agent_outer.tool_plain
    async def foobar(x: str) -> str:
        result_ = await agent_inner.run(x)
        return result_.output

    with capture_run_messages() as messages:
        result = agent_outer.run_sync('foobar')

    assert result.output == snapshot('{"foobar":"inner agent result"}')
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='foobar', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foobar', args={'x': 'a'}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foobar',
                        content='inner agent result',
                        tool_call_id=IsStr(),
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"foobar":"inner agent result"}')],
                usage=RequestUsage(input_tokens=54, output_tokens=11),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


class Bar(BaseModel):
    c: int
    d: str


def test_custom_output_type_sync() -> None:
    agent = Agent('test', output_type=Foo)

    assert agent.run_sync('Hello').output == snapshot(Foo(a=0, b='a'))
    assert agent.run_sync('Hello', output_type=Bar).output == snapshot(Bar(c=0, d='a'))
    assert agent.run_sync('Hello', output_type=str).output == snapshot('success (no tool calls)')
    assert agent.run_sync('Hello', output_type=int).output == snapshot(0)


async def test_custom_output_type_async() -> None:
    agent = Agent('test')

    result = await agent.run('Hello')
    assert result.output == snapshot('success (no tool calls)')

    result = await agent.run('Hello', output_type=Foo)
    assert result.output == snapshot(Foo(a=0, b='a'))
    result = await agent.run('Hello', output_type=int)
    assert result.output == snapshot(0)


def test_custom_output_type_invalid() -> None:
    agent = Agent('test')

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Any) -> Any:  # pragma: no cover
        return o

    with pytest.raises(UserError, match='Cannot set a custom run `output_type` when the agent has output validators'):
        agent.run_sync('Hello', output_type=int)


def test_history_with_extensionless_image_url_dumps_after_run() -> None:
    """A run with an extensionless `ImageUrl` in its history and in a tool return completes, and its history serializes."""

    def model(messages: list[ModelMessage], agent_info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for part in messages[-1].parts):
            return ModelResponse(parts=[TextPart('ok')])
        return ModelResponse(parts=[ToolCallPart('get_file', {})])

    agent = Agent(FunctionModel(model))

    @agent.tool_plain
    def get_file() -> dict[str, ImageUrl]:
        return {'file': ImageUrl(url='https://example.com/image')}

    result = agent.run_sync(
        'hello',
        message_history=[ModelRequest(parts=[UserPromptPart(content=[ImageUrl(url='https://example.com/image')])])],
    )
    dumped = json.loads(result.all_messages_json())
    assert dumped[0]['parts'][0]['content'][0]['media_type'] is None
    assert dumped[3]['parts'][0]['content']['file']['media_type'] is None
    # The dumped history validates back into URL parts and can be run again.
    agent.run_sync('again', message_history=ModelMessagesTypeAdapter.validate_python(dumped))


def test_binary_content_serializable():
    agent = Agent('test')

    content = BinaryContent(data=b'Hello', media_type='text/plain')
    result = agent.run_sync(['Hello', content])

    serialized = result.all_messages_json()
    assert json.loads(serialized) == snapshot(
        [
            {
                'parts': [
                    {
                        'content': [
                            'Hello',
                            {
                                'data': 'SGVsbG8=',
                                'media_type': 'text/plain',
                                'vendor_metadata': None,
                                'kind': 'binary',
                                'identifier': 'f7ff9e',
                            },
                        ],
                        'timestamp': IsStr(),
                        'part_kind': 'user-prompt',
                    }
                ],
                'timestamp': IsStr(),
                'instructions': None,
                'kind': 'request',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'state': 'complete',
            },
            {
                'parts': [
                    {
                        'content': 'success (no tool calls)',
                        'id': None,
                        'provider_name': None,
                        'part_kind': 'text',
                        'provider_details': None,
                        'citations': None,
                    }
                ],
                'usage': {
                    'input_tokens': 56,
                    'cache_write_tokens': 0,
                    'cache_write_1h_tokens': 0,
                    'cache_read_tokens': 0,
                    'output_tokens': 4,
                    'output_reasoning_tokens': 0,
                    'input_audio_tokens': 0,
                    'cache_audio_read_tokens': 0,
                    'output_audio_tokens': 0,
                    'audio_seconds': 0.0,
                    'details': {},
                    'cost': None,
                },
                'model_name': 'test',
                'model_id': 'test:test',
                'provider_name': 'test',
                'request_timestamp': IsStr(),
                'duration': IsStr(),
                'provider_details': None,
                'provider_response_id': None,
                'provider_url': None,
                'pricing_provider': None,
                'canonical_system': None,
                'timestamp': IsStr(),
                'kind': 'response',
                'finish_reason': None,
                'state': 'complete',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'history_digest': None,
                'failed_attempts': None,
                'workspace_ref': None,
            },
        ]
    )

    # We also need to be able to round trip the serialized messages.
    messages = ModelMessagesTypeAdapter.validate_json(serialized)
    assert messages == result.all_messages()


def test_image_url_serializable_missing_media_type():
    agent = Agent('test')
    content = ImageUrl('https://example.com/chart.jpeg')
    result = agent.run_sync(['Hello', content])
    serialized = result.all_messages_json()
    assert json.loads(serialized) == snapshot(
        [
            {
                'parts': [
                    {
                        'content': [
                            'Hello',
                            {
                                'url': 'https://example.com/chart.jpeg',
                                'force_download': False,
                                'vendor_metadata': None,
                                'kind': 'image-url',
                                'media_type': 'image/jpeg',
                                'identifier': 'a72e39',
                            },
                        ],
                        'timestamp': IsStr(),
                        'part_kind': 'user-prompt',
                    }
                ],
                'timestamp': IsStr(),
                'instructions': None,
                'kind': 'request',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'state': 'complete',
            },
            {
                'parts': [
                    {
                        'content': 'success (no tool calls)',
                        'id': None,
                        'provider_name': None,
                        'part_kind': 'text',
                        'provider_details': None,
                        'citations': None,
                    }
                ],
                'usage': {
                    'input_tokens': 51,
                    'cache_write_tokens': 0,
                    'cache_write_1h_tokens': 0,
                    'cache_read_tokens': 0,
                    'output_tokens': 4,
                    'output_reasoning_tokens': 0,
                    'input_audio_tokens': 0,
                    'cache_audio_read_tokens': 0,
                    'output_audio_tokens': 0,
                    'audio_seconds': 0.0,
                    'details': {},
                    'cost': None,
                },
                'model_name': 'test',
                'model_id': 'test:test',
                'timestamp': IsStr(),
                'request_timestamp': IsStr(),
                'duration': IsStr(),
                'provider_name': 'test',
                'provider_details': None,
                'provider_url': None,
                'pricing_provider': None,
                'canonical_system': None,
                'provider_response_id': None,
                'kind': 'response',
                'finish_reason': None,
                'state': 'complete',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'history_digest': None,
                'failed_attempts': None,
                'workspace_ref': None,
            },
        ]
    )

    # We also need to be able to round trip the serialized messages.
    messages = ModelMessagesTypeAdapter.validate_json(serialized)
    part = message_part(messages, UserPromptPart)
    content = part.content[1]
    assert isinstance(content, ImageUrl)
    assert content.media_type == 'image/jpeg'
    assert messages == result.all_messages()


def test_image_url_serializable():
    agent = Agent('test')

    content = ImageUrl('https://example.com/chart', media_type='image/jpeg')
    result = agent.run_sync(['Hello', content])

    serialized = result.all_messages_json()
    assert json.loads(serialized) == snapshot(
        [
            {
                'parts': [
                    {
                        'content': [
                            'Hello',
                            {
                                'url': 'https://example.com/chart',
                                'force_download': False,
                                'vendor_metadata': None,
                                'kind': 'image-url',
                                'media_type': 'image/jpeg',
                                'identifier': 'bdd86d',
                            },
                        ],
                        'timestamp': IsStr(),
                        'part_kind': 'user-prompt',
                    }
                ],
                'timestamp': IsStr(),
                'instructions': None,
                'kind': 'request',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'state': 'complete',
            },
            {
                'parts': [
                    {
                        'content': 'success (no tool calls)',
                        'id': None,
                        'provider_name': None,
                        'part_kind': 'text',
                        'provider_details': None,
                        'citations': None,
                    }
                ],
                'usage': {
                    'input_tokens': 51,
                    'cache_write_tokens': 0,
                    'cache_write_1h_tokens': 0,
                    'cache_read_tokens': 0,
                    'output_tokens': 4,
                    'output_reasoning_tokens': 0,
                    'input_audio_tokens': 0,
                    'cache_audio_read_tokens': 0,
                    'output_audio_tokens': 0,
                    'audio_seconds': 0.0,
                    'details': {},
                    'cost': None,
                },
                'model_name': 'test',
                'model_id': 'test:test',
                'timestamp': IsStr(),
                'request_timestamp': IsStr(),
                'duration': IsStr(),
                'provider_name': 'test',
                'provider_details': None,
                'provider_url': None,
                'pricing_provider': None,
                'canonical_system': None,
                'provider_response_id': None,
                'kind': 'response',
                'finish_reason': None,
                'state': 'complete',
                'run_id': IsStr(),
                'conversation_id': IsStr(),
                'metadata': None,
                'history_digest': None,
                'failed_attempts': None,
                'workspace_ref': None,
            },
        ]
    )

    # We also need to be able to round trip the serialized messages.
    messages = ModelMessagesTypeAdapter.validate_json(serialized)
    part = message_part(messages, UserPromptPart)
    content = part.content[1]
    assert isinstance(content, ImageUrl)
    assert content.media_type == 'image/jpeg'
    assert messages == result.all_messages()


def test_tool_returning_binary_content_directly():
    """Test that a tool returning BinaryContent directly works correctly."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('get_image', {})])
        else:
            return ModelResponse(parts=[TextPart('Image received')])

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def get_image() -> BinaryContent:
        """Return a simple image."""
        png_data = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xf6\x178\x00\x00\x00\x00IEND\xaeB`\x82'
        return BinaryContent(png_data, media_type='image/png')

    # This should work without the serialization error
    result = agent.run_sync('Get an image')
    assert result.output == 'Image received'


def test_tool_returning_binary_content_with_identifier():
    """Test that a tool returning BinaryContent directly works correctly."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('get_image', {})])
        else:
            return ModelResponse(parts=[TextPart('Image received')])

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def get_image() -> BinaryContent:
        """Return a simple image."""
        png_data = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xf6\x178\x00\x00\x00\x00IEND\xaeB`\x82'
        return BinaryContent(png_data, media_type='image/png', identifier='image_id_1')

    # This should work without the serialization error
    result = agent.run_sync('Get an image')
    assert result.all_messages()[2] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='get_image',
                    content=IsInstance(BinaryContent),
                    tool_call_id=IsStr(),
                    timestamp=IsDatetime(),
                )
            ],
            timestamp=IsNow(tz=UTC),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_tool_returning_file_url_with_identifier():
    """Test that a tool returning FileUrl subclasses with identifiers works correctly."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('get_files', {})])
        else:
            return ModelResponse(parts=[TextPart('Files received')])

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def get_files():
        """Return various file URLs with custom identifiers."""
        return [
            ImageUrl(url='https://example.com/image.jpg', identifier='img_001'),
            VideoUrl(url='https://example.com/video.mp4', identifier='vid_002'),
            AudioUrl(url='https://example.com/audio.mp3', identifier='aud_003'),
            DocumentUrl(url='https://example.com/document.pdf', identifier='doc_004'),
        ]

    result = agent.run_sync('Get some files')
    assert result.all_messages()[2] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='get_files',
                    content=[
                        ImageUrl(url='https://example.com/image.jpg', _identifier='img_001'),
                        VideoUrl(url='https://example.com/video.mp4', _identifier='vid_002'),
                        AudioUrl(url='https://example.com/audio.mp3', _identifier='aud_003'),
                        DocumentUrl(url='https://example.com/document.pdf', _identifier='doc_004'),
                    ],
                    tool_call_id=IsStr(),
                    timestamp=IsDatetime(),
                )
            ],
            timestamp=IsNow(tz=UTC),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_raise_error_when_system_prompt_is_set():
    agent = Agent('test', instructions='An instructions!')

    @agent.system_prompt
    def system_prompt() -> str:
        return 'A system prompt!'

    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[
                SystemPromptPart(content='A system prompt!', timestamp=IsNow(tz=UTC)),
                UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
            ],
            timestamp=IsNow(tz=UTC),
            instructions='An instructions!',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_raise_error_when_instructions_is_set():
    agent = Agent('test', system_prompt='A system prompt!')

    @agent.instructions
    def instructions() -> str:
        return 'An instructions!'

    @agent.instructions
    def empty_instructions() -> str:
        return ''

    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[
                SystemPromptPart(content='A system prompt!', timestamp=IsNow(tz=UTC)),
                UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
            ],
            timestamp=IsNow(tz=UTC),
            instructions='An instructions!',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_both_instructions_and_system_prompt_are_set():
    agent = Agent('test', instructions='An instructions!', system_prompt='A system prompt!')
    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[
                SystemPromptPart(content='A system prompt!', timestamp=IsNow(tz=UTC)),
                UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
            ],
            timestamp=IsNow(tz=UTC),
            instructions='An instructions!',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_decorator_without_parenthesis():
    agent = Agent('test')

    @agent.instructions
    def instructions() -> str:
        return 'You are a helpful assistant.'

    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
            timestamp=IsNow(tz=UTC),
            instructions='You are a helpful assistant.',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_decorator_with_parenthesis():
    agent = Agent('test')

    @agent.instructions()
    def instructions_2() -> str:
        return 'You are a helpful assistant.'

    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
            timestamp=IsNow(tz=UTC),
            instructions='You are a helpful assistant.',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_with_message_history():
    agent = Agent('test', instructions='You are a helpful assistant.')
    result = agent.run_sync(
        'Hello',
        message_history=[ModelRequest(parts=[SystemPromptPart(content='You are a helpful assistant')])],
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(parts=[SystemPromptPart(content='You are a helpful assistant', timestamp=IsNow(tz=UTC))]),
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=56, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == result.all_messages()[-2:]


def test_instructions_parameter_with_sequence():
    def instructions() -> str:
        return 'You are a potato.'

    def empty_instructions() -> str:
        return ''

    agent = Agent('test', instructions=('You are a helpful assistant.', empty_instructions, instructions))
    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
            timestamp=IsNow(tz=UTC),
            instructions="""\
You are a helpful assistant.

You are a potato.\
""",
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_instructions_during_run():
    agent = Agent('test', instructions='You are a helpful assistant.')
    result = agent.run_sync('Hello', instructions='Your task is to greet people.')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
            timestamp=IsNow(tz=UTC),
            instructions="""\
You are a helpful assistant.

Your task is to greet people.\
""",
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )

    result2 = agent.run_sync('Hello again!')
    assert result2.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[UserPromptPart(content='Hello again!', timestamp=IsDatetime())],
            timestamp=IsNow(tz=UTC),
            instructions='You are a helpful assistant.',
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_multi_agent_instructions_with_structured_output():
    """Test that Agent2 uses its own instructions when called with Agent1's history.

    Reproduces issue #3207: when running agents sequentially with no user_prompt
    and structured output, Agent2's instructions were ignored.
    """

    class Output(BaseModel):
        text: str

    agent1 = Agent('test', instructions='Agent 1 instructions')
    agent2 = Agent('test', instructions='Agent 2 instructions', output_type=Output)

    result1 = agent1.run_sync('Hello')

    result2 = agent2.run_sync(message_history=result1.new_messages())
    messages = result2.new_messages()

    assert messages == snapshot(
        [
            ModelRequest(
                parts=[],
                timestamp=IsNow(tz=UTC),
                instructions='Agent 2 instructions',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='final_result', args={'text': 'a'}, tool_call_id=IsStr(), tool_kind='output')
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # Verify Agent2's retry requests used Agent2's instructions (not Agent1's)
    requests = [m for m in messages if isinstance(m, ModelRequest)]
    assert any(r.instructions == 'Agent 2 instructions' for r in requests)


def test_empty_final_response():
    """An empty final response asks the model for text rather than reusing text sent alongside a tool call."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart('foo'), ToolCallPart('my_tool', {'x': 1})])
        elif len(messages) == 3:
            return ModelResponse(parts=[TextPart('bar'), ToolCallPart('my_tool', {'x': 2})])
        elif len(messages) == 5:
            return ModelResponse(parts=[])
        else:
            return ModelResponse(parts=[TextPart('baz')])

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def my_tool(x: int) -> int:
        return x * 2

    result = agent.run_sync('Hello')
    assert result.output == 'baz'

    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='foo'),
                    ToolCallPart(tool_name='my_tool', args={'x': 1}, tool_call_id=IsStr()),
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool',
                        content=2,
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='bar'),
                    ToolCallPart(tool_name='my_tool', args={'x': 2}, tool_call_id=IsStr()),
                ],
                usage=RequestUsage(input_tokens=52, output_tokens=10),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='my_tool',
                        content=4,
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=53, output_tokens=10),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please return text or call a tool.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='baz')],
                usage=RequestUsage(input_tokens=61, output_tokens=11),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_agent_run_result_serialization() -> None:
    agent = Agent('test', output_type=Foo)
    result = agent.run_sync('Hello')

    # Check that dump_json doesn't raise an error
    adapter = TypeAdapter(AgentRunResult[Foo])
    serialized_data = adapter.dump_json(result)

    # Check that we can load the data back
    deserialized_result = adapter.validate_json(serialized_data)
    assert deserialized_result == result


def test_agent_repr() -> None:
    agent = Agent()
    assert repr(agent) == snapshot(
        "Agent(model=None, name=None, end_strategy='graceful', model_settings=None, output_type=<class 'str'>)"
    )


async def test_agent_context_manager_no_model():
    agent = Agent()
    async with agent:
        pass


@requires_openai
async def test_provider_lifecycle_closes_client():
    """Provider lifecycle closes owned HTTP client on exit.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider = OpenAIProvider(api_key='test-key')
    async with provider:
        http_client = provider.client._client  # pyright: ignore[reportPrivateUsage]
        assert not http_client.is_closed
    assert http_client.is_closed


@requires_openai
async def test_provider_reentrant_lifecycle():
    """Reentrant provider lifecycle keeps client open until outermost exit.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider = OpenAIProvider(api_key='test-key')
    async with provider:
        http_client = provider.client._client  # pyright: ignore[reportPrivateUsage]
        async with provider:
            assert not http_client.is_closed
        assert not http_client.is_closed
    assert http_client.is_closed


@requires_openai
async def test_provider_aexit_without_aenter():
    """Calling __aexit__ without __aenter__ is a no-op (no crash).

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider = OpenAIProvider(api_key='test-key')
    await provider.__aexit__(None, None, None)
    # Clean up the owned http client to avoid ResourceWarning from __del__
    assert provider._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
    await provider._own_http_client.aclose()  # pyright: ignore[reportPrivateUsage]


@requires_openai
async def test_provider_aexit_without_aenter_then_async_with():
    """Bare __aexit__ before any __aenter__ must not corrupt later lifecycle state."""
    provider = OpenAIProvider(api_key='test-key')
    await provider.__aexit__(None, None, None)
    async with provider:
        assert provider._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
        assert not provider._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]
    assert provider._own_http_client.is_closed  # pyright: ignore[reportPrivateUsage]


@requires_openai
@pytest.mark.parametrize('cancelled', [False, True])
async def test_agent_aexit_without_aenter_then_async_with(cancelled: bool):
    """A bare `__aexit__` with no matching `__aenter__` is a no-op, in a cancelled scope too, so later pairs set up.

    No request is made, so this isn't a VCR test.
    """
    provider = OpenAIProvider(api_key='test-key')
    agent = Agent(OpenAIChatModel('gpt-4o', provider=provider))

    with anyio.CancelScope() as scope:
        if cancelled:
            scope.cancel()
        await agent.__aexit__(None, None, None)

    async with agent:
        assert not provider.client.is_closed()
    assert provider.client.is_closed()


@requires_openai
async def test_agent_exit_in_cancelled_scope_closes_provider():
    """An agent whose exit runs inside a cancelled scope still closes its provider, and a later entry starts over.

    The exit's lock acquire is a cancellation checkpoint. If the cancellation lands there, the agent counts as
    entered for good, so no later pair enters or exits its model. No request is made, so this isn't a VCR test.
    """
    provider = OpenAIProvider(api_key='test-key')
    agent = Agent(OpenAIChatModel('gpt-4o', provider=provider))

    with anyio.CancelScope() as scope:
        async with agent:
            assert not provider.client.is_closed()
            scope.cancel()
    assert provider.client.is_closed()

    async with agent:
        assert not provider.client.is_closed()
    assert provider.client.is_closed()


async def test_agent_exit_in_cancelled_scope_cuts_unshielded_exit():
    """A cancelled scope still cuts the exit of a model that doesn't shield it, and a later entry starts over.

    No request is made, so this isn't a VCR test.
    """
    events: list[str] = []
    agent = Agent(CheckpointingLifecycleModel(events, include_exit_exception=False))

    with anyio.CancelScope() as scope:
        async with agent:
            scope.cancel()
    assert events == ['enter']

    async with agent:
        assert events == ['enter', 'enter']
    assert events == ['enter', 'enter', 'exit']


async def test_agent_exit_in_cancelled_scope_raises_close_error():
    """A close that fails while a cancelled scope unwinds raises, as it does from every other exit.

    No request is made, so this isn't a VCR test.
    """
    events: list[str] = []
    agent = Agent(LifecycleTrackingModel(events, include_exit_exception=False, fail_exit=True))

    with pytest.raises(ValueError, match='exit failed'):
        with anyio.CancelScope() as scope:
            async with agent:
                scope.cancel()
                await anyio.sleep_forever()
    assert events == ['enter', 'exit']

    with pytest.raises(ValueError, match='exit failed'):
        async with agent:
            assert events == ['enter', 'exit', 'enter']
    assert events == ['enter', 'exit', 'enter', 'exit']


@requires_openai
async def test_provider_exit_in_cancelled_scope_closes_client():
    """A provider whose exit runs inside a cancelled scope still closes its client, and a later entry reopens it.

    No request is made, so this isn't a VCR test.
    """
    provider = OpenAIProvider(api_key='test-key')

    with anyio.CancelScope() as scope:
        async with provider:
            assert not provider.client.is_closed()
            scope.cancel()
    assert provider.client.is_closed()

    async with provider:
        assert not provider.client.is_closed()
    assert provider.client.is_closed()


@requires_openai
async def test_provider_reentry_after_close():
    """Provider can be re-entered after exit by recreating the HTTP client."""
    provider = OpenAIProvider(api_key='test-key')

    async with provider:
        first_client = provider.client._client  # pyright: ignore[reportPrivateUsage]
        assert not first_client.is_closed
    assert first_client.is_closed

    async with provider:
        second_client = provider.client._client  # pyright: ignore[reportPrivateUsage]
        assert not second_client.is_closed
        assert second_client is not first_client
    assert second_client.is_closed


@requires_openai
async def test_gateway_provider_reentry_after_close():
    """Gateway provider restores event_hooks on re-entry."""
    from pydantic_ai.providers.gateway import (
        _GatewayRequestHook,  # pyright: ignore[reportPrivateUsage]
        gateway_provider,
    )

    provider = gateway_provider('openai', api_key='test-key', base_url='https://gateway.example.com/proxy')

    async with provider:
        first_client = provider._own_http_client  # pyright: ignore[reportPrivateUsage]
        assert first_client is not None
        assert not first_client.is_closed
        assert sum(isinstance(hook, _GatewayRequestHook) for hook in first_client.event_hooks['request']) == 1
    assert first_client.is_closed

    async with provider:
        second_client = provider._own_http_client  # pyright: ignore[reportPrivateUsage]
        assert second_client is not None
        assert not second_client.is_closed
        assert second_client is not first_client
        assert sum(isinstance(hook, _GatewayRequestHook) for hook in second_client.event_hooks['request']) == 1
    assert second_client.is_closed


@requires_openai
async def test_azure_provider_lifecycle_closes_client():
    """Azure provider lifecycle closes owned HTTP client on exit.

    Regression test for PR #4421 (provider lifecycle management).
    https://github.com/pydantic/pydantic-ai/pull/4421
    """
    provider = AzureProvider(
        azure_endpoint='https://test.openai.azure.com',
        api_key='test-key',
        api_version='2024-02-01',
    )
    async with provider:
        http_client = provider.client._client  # pyright: ignore[reportPrivateUsage]
        assert not http_client.is_closed
    assert http_client.is_closed


@pytest.mark.filterwarnings('ignore:`GitHubProvider` is deprecated:pydantic_ai._warnings.PydanticAIDeprecationWarning')
@pytest.mark.parametrize(
    'provider_factory',
    [
        pytest.param(lambda: OpenAIProvider(api_key='t'), marks=[requires_openai], id='openai'),
        pytest.param(lambda: AnthropicProvider(api_key='t'), marks=[requires_anthropic], id='anthropic'),
        pytest.param(lambda: GroqProvider(api_key='t'), marks=[requires_groq], id='groq'),
        pytest.param(lambda: MistralProvider(api_key='t'), marks=[requires_mistral], id='mistral'),
        pytest.param(lambda: CohereProvider(api_key='t'), marks=[requires_cohere], id='cohere'),
        pytest.param(lambda: GoogleProvider(api_key='t'), marks=[requires_google], id='google'),
        pytest.param(
            lambda: AzureProvider(azure_endpoint='https://t.openai.azure.com', api_key='t', api_version='2024-02-01'),
            marks=[requires_openai],
            id='azure',
        ),
        pytest.param(lambda: CerebrasProvider(api_key='t'), marks=[requires_openai], id='cerebras'),
        pytest.param(lambda: CrusoeProvider(api_key='t'), marks=[requires_openai], id='crusoe'),
        pytest.param(lambda: DeepSeekProvider(api_key='t'), marks=[requires_openai], id='deepseek'),
        pytest.param(lambda: FireworksProvider(api_key='t'), marks=[requires_openai], id='fireworks'),
        pytest.param(lambda: GitHubProvider(api_key='t'), marks=[requires_openai], id='github'),  # pyright: ignore[reportDeprecated]
        pytest.param(lambda: HerokuProvider(api_key='t'), marks=[requires_openai], id='heroku'),
        pytest.param(lambda: LiteLLMProvider(api_key='t'), marks=[requires_litellm], id='litellm'),
        pytest.param(lambda: MetaProvider(api_key='t'), marks=[requires_openai], id='meta'),
        pytest.param(lambda: MoonshotAIProvider(api_key='t'), marks=[requires_openai], id='moonshotai'),
        pytest.param(lambda: NebiusProvider(api_key='t'), marks=[requires_openai], id='nebius'),
        pytest.param(
            lambda: OllamaProvider(base_url='http://localhost:11434/v1'), marks=[requires_openai], id='ollama'
        ),
        pytest.param(lambda: OpenRouterProvider(api_key='t'), marks=[requires_openai], id='openrouter'),
        pytest.param(lambda: OtariProvider(api_key='t'), marks=[requires_openai], id='otari'),
        pytest.param(lambda: OVHcloudProvider(api_key='t'), marks=[requires_openai], id='ovhcloud'),
        pytest.param(lambda: SambaNovaProvider(api_key='t'), marks=[requires_openai], id='sambanova'),
        pytest.param(lambda: StavProvider(api_key='t'), marks=[requires_openai], id='stav'),
        pytest.param(lambda: TogetherProvider(api_key='t'), marks=[requires_openai], id='together'),
        pytest.param(lambda: VercelProvider(api_key='t'), marks=[requires_openai], id='vercel'),
        pytest.param(lambda: AlibabaProvider(api_key='t'), marks=[requires_openai], id='alibaba'),
        pytest.param(lambda: VLLMProvider(base_url='http://localhost:8000/v1'), marks=[requires_openai], id='vllm'),
    ],
)
async def test_provider_reentry_recreates_http_client(provider_factory: Callable[[], Provider[Any]]):
    """All providers with _own_http_client properly close on exit and recreate on re-entry."""
    provider = provider_factory()
    assert provider._own_http_client is not None  # pyright: ignore[reportPrivateUsage]

    async with provider:
        first_client = provider._own_http_client  # pyright: ignore[reportPrivateUsage]
        assert first_client is not None
        assert not first_client.is_closed
    assert first_client.is_closed

    async with provider:
        second_client = provider._own_http_client  # pyright: ignore[reportPrivateUsage]
        assert second_client is not None
        assert not second_client.is_closed
        assert second_client is not first_client
    assert second_client.is_closed


def test_tool_call_with_validation_value_error_serializable():
    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('foo_tool', {'bar': 0})])
        elif len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('foo_tool', {'bar': 1})])
        else:
            return ModelResponse(parts=[TextPart('Tool returned 1')])

    agent = Agent(FunctionModel(llm))

    class Foo(BaseModel):
        bar: int

        @field_validator('bar')
        def validate_bar(cls, v: int) -> int:
            if v == 0:
                raise ValueError('bar cannot be 0')
            return v

    @agent.tool_plain
    def foo_tool(foo: Foo) -> int:
        return foo.bar

    result = agent.run_sync('Hello')
    assert json.loads(result.all_messages_json())[2] == snapshot(
        {
            'parts': [
                {
                    'content': [
                        {'type': 'value_error', 'loc': ['bar'], 'msg': 'Value error, bar cannot be 0', 'input': 0}
                    ],
                    'tool_name': 'foo_tool',
                    'tool_call_id': IsStr(),
                    'tool_kind': None,
                    'ui_visibility': None,
                    'metadata': None,
                    'timestamp': IsStr(),
                    'outcome': 'retried',
                    'retry': {'cause': 'validation_error', 'attempt': 1, 'max_retries': 1},
                    'answered_by': None,
                    'part_kind': 'tool-return',
                    'content_file_digests': [],
                }
            ],
            'timestamp': IsStr(),
            'instructions': None,
            'kind': 'request',
            'run_id': IsStr(),
            'conversation_id': IsStr(),
            'metadata': None,
            'state': 'complete',
        }
    )


def test_unsupported_output_mode():
    class Foo(BaseModel):
        bar: str

    def hello(_: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('hello')])  # pragma: no cover

    model = FunctionModel(hello, profile=ModelProfile(supports_tools=False, supports_json_schema_output=False))

    agent = Agent(model, output_type=NativeOutput(Foo))

    with pytest.raises(UserError, match=re.escape('Native structured output is not supported by this model.')):
        agent.run_sync('Hello')

    agent = Agent(model, output_type=ToolOutput(Foo))

    with pytest.raises(UserError, match=re.escape('Tool output is not supported by this model.')):
        agent.run_sync('Hello')

    agent = Agent(model, output_type=BinaryImage)

    with pytest.raises(UserError, match=re.escape('Image output is not supported by this model.')):
        agent.run_sync('Hello')


def test_multimodal_tool_response():
    """Test ToolReturn with custom content and tool return."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart('Starting analysis'), ToolCallPart('analyze_data', {})])
        else:
            return ModelResponse(
                parts=[
                    TextPart('Analysis completed'),
                ]
            )

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def analyze_data() -> ToolReturn:
        return ToolReturn(
            return_value='Data analysis completed successfully',
            content=[
                'Here are the analysis results:',
                ImageUrl('https://example.com/chart.jpg'),
                'The chart shows positive trends.',
            ],
            metadata={'foo': 'bar'},
        )

    result = agent.run_sync('Please analyze the data')

    # Verify final output
    assert result.output == 'Analysis completed'

    # Verify message history contains the expected parts

    # Verify the complete message structure using snapshot
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Please analyze the data', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='Starting analysis'),
                    ToolCallPart(
                        tool_name='analyze_data',
                        args={},
                        tool_call_id=IsStr(),
                    ),
                ],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='analyze_data',
                        content='Data analysis completed successfully',
                        tool_call_id=IsStr(),
                        metadata={'foo': 'bar'},
                        timestamp=IsNow(tz=UTC),
                    ),
                    UserPromptPart(
                        content=[
                            'Here are the analysis results:',
                            ImageUrl(url='https://example.com/chart.jpg', identifier='672a5c'),
                            'The chart shows positive trends.',
                        ],
                        timestamp=IsNow(tz=UTC),
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Analysis completed')],
                usage=RequestUsage(input_tokens=70, output_tokens=6),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_plain_tool_response():
    """Test ToolReturn with custom content and tool return."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart('Starting analysis'), ToolCallPart('analyze_data', {})])
        else:
            return ModelResponse(
                parts=[
                    TextPart('Analysis completed'),
                ]
            )

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def analyze_data() -> ToolReturn:
        return ToolReturn(
            return_value='Data analysis completed successfully',
            metadata={'foo': 'bar'},
        )

    result = agent.run_sync('Please analyze the data')

    # Verify final output
    assert result.output == 'Analysis completed'

    # Verify message history contains the expected parts

    # Verify the complete message structure using snapshot
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Please analyze the data', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content='Starting analysis'),
                    ToolCallPart(
                        tool_name='analyze_data',
                        args={},
                        tool_call_id=IsStr(),
                    ),
                ],
                usage=RequestUsage(input_tokens=54, output_tokens=4),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='analyze_data',
                        content='Data analysis completed successfully',
                        tool_call_id=IsStr(),
                        metadata={'foo': 'bar'},
                        timestamp=IsNow(tz=UTC),
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Analysis completed')],
                usage=RequestUsage(input_tokens=58, output_tokens=6),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_many_multimodal_tool_response():
    """Test ToolReturn with custom content and tool return."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[TextPart('Starting analysis'), ToolCallPart('analyze_data', {})])
        else:
            return ModelResponse(  # pragma: no cover
                parts=[
                    TextPart('Analysis completed'),
                ]
            )

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def analyze_data() -> list[Any]:
        return [
            ToolReturn(
                return_value='Data analysis completed successfully',
                content=[
                    'Here are the analysis results:',
                    ImageUrl('https://example.com/chart.jpg'),
                    'The chart shows positive trends.',
                ],
                metadata={'foo': 'bar'},
            ),
            'Something else',
        ]

    with pytest.raises(
        UserError,
        match=re.escape(
            "The return value of tool 'analyze_data' contains invalid nested `ToolReturn` objects. `ToolReturn` should be used directly."
        ),
    ):
        agent.run_sync('Please analyze the data')


def test_override_toolsets():
    foo_toolset = FunctionToolset()

    @foo_toolset.tool_plain
    def foo() -> str:
        return 'Hello from foo'

    prepared_tool_names: list[list[str]] = []
    available_tool_names: list[set[str]] = []

    async def prepare_tools(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        nonlocal prepared_tool_names
        prepared_tool_names.append([tool_def.name for tool_def in tool_defs])
        available_tool_names.append(ctx.available_tool_names)
        return tool_defs

    agent = Agent('test', toolsets=[foo_toolset], capabilities=[PrepareTools(prepare_tools)])

    @agent.tool_plain
    def baz() -> str:
        return 'Hello from baz'

    result = agent.run_sync('Hello')
    assert prepared_tool_names[-1] == snapshot(['baz', 'foo'])
    assert available_tool_names[-1] == {'baz', 'foo'}
    assert result.output == snapshot('{"baz":"Hello from baz","foo":"Hello from foo"}')

    bar_toolset = FunctionToolset()

    @bar_toolset.tool_plain
    def bar() -> str:
        return 'Hello from bar'

    with agent.override(toolsets=[bar_toolset]):
        result = agent.run_sync('Hello')
    assert prepared_tool_names[-1] == snapshot(['baz', 'bar'])
    assert result.output == snapshot('{"baz":"Hello from baz","bar":"Hello from bar"}')

    with agent.override(toolsets=[]):
        result = agent.run_sync('Hello')
    assert prepared_tool_names[-1] == snapshot(['baz'])
    assert result.output == snapshot('{"baz":"Hello from baz"}')

    result = agent.run_sync('Hello', toolsets=[bar_toolset])
    assert prepared_tool_names[-1] == snapshot(['baz', 'foo', 'bar'])
    assert result.output == snapshot('{"baz":"Hello from baz","foo":"Hello from foo","bar":"Hello from bar"}')

    with agent.override(toolsets=[]):
        result = agent.run_sync('Hello', toolsets=[bar_toolset])
    assert prepared_tool_names[-1] == snapshot(['baz'])
    assert result.output == snapshot('{"baz":"Hello from baz"}')


class _ToolsetOnlyAgent(AbstractAgent[None, str]):
    """A third-party `AbstractAgent`: it has toolsets, and no way to add more after construction.

    `construction_toolsets` has to answer for agents like this too, and the answer is simply their
    `toolsets` -- there is nothing later to subtract. Written out here rather than mocked so the
    claim is about a real `AbstractAgent` subclass.
    """

    def __init__(self, toolsets: Sequence[AbstractToolset[None]]) -> None:
        self._toolsets = toolsets

    @property
    def toolsets(self) -> Sequence[AbstractToolset[None]]:
        return self._toolsets

    @property
    def model(self) -> Model | KnownModelName | str | None:
        raise NotImplementedError

    @property
    def name(self) -> str | None:
        raise NotImplementedError

    @name.setter
    def name(self, value: str | None) -> None:
        raise NotImplementedError

    @property
    def description(self) -> str | None:
        raise NotImplementedError

    @description.setter
    def description(self, value: TemplateStr[None] | str | None) -> None:
        raise NotImplementedError

    @property
    def deps_type(self) -> type:
        raise NotImplementedError

    @property
    def output_type(self) -> OutputSpec[str]:
        raise NotImplementedError

    @property
    def event_stream_handler(self) -> EventStreamHandler[None] | None:
        raise NotImplementedError

    def iter(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def override(self, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def __aenter__(self) -> AbstractAgent[None, str]:
        raise NotImplementedError

    async def __aexit__(self, *args: Any) -> bool | None:
        raise NotImplementedError


def test_construction_toolsets_ignores_overrides():
    """`_construction_toolsets` reports what the agent was built with, not later additions.

    Durable execution reads it to tell construction-time toolsets — wrapped in activities/steps/tasks
    when the capability bound — from ones that arrive later and were never wrapped. `toolsets`
    can't serve that purpose because it includes decorator registrations and returns the *overridden*
    list while an override is in scope.
    Not reachable through the public API on a plain `Agent`: the distinction only matters inside a
    workflow or flow. This unit test pins the list arithmetic itself: what `override` and a
    `@agent.toolset` each do to the two lists, wrapper unwrapping, and the plain-`AbstractAgent`
    fallback. The end-to-end rejection they enable there is covered by the durability corpora:
    `tests/durable_exec/temporal/test_durability_tools.py`, `tests/durable_exec/test_dbos.py`, and
    `tests/durable_exec/test_prefect.py`.
    """
    registered = FunctionToolset(id='registered')
    agent = Agent('test', toolsets=[registered])
    overriding = FunctionToolset(id='overriding')

    with agent.override(toolsets=[overriding], tools=[lambda: 'hi']):
        # The agent's own function toolset leads both lists; only the user toolsets differ.
        assert list(agent.toolsets)[1:] == [overriding]
        assert list(agent._construction_toolsets)[1:] == [registered]  # pyright: ignore[reportPrivateUsage]
        assert agent.toolsets[0] is not agent._construction_toolsets[0]  # pyright: ignore[reportPrivateUsage]

    assert list(agent._construction_toolsets) == list(agent.toolsets)  # pyright: ignore[reportPrivateUsage]

    @agent.toolset(id='decorated')
    def decorated_toolset(ctx: RunContext[Any]) -> FunctionToolset[Any]:
        return FunctionToolset()

    assert isinstance(decorated_toolset(RunContext(deps=None, model=TestModel(), usage=RunUsage())), FunctionToolset)
    assert [toolset.id for toolset in agent.toolsets] == ['<agent>', 'registered', 'decorated']
    assert [toolset.id for toolset in agent._construction_toolsets] == [  # pyright: ignore[reportPrivateUsage]
        '<agent>',
        'registered',
    ]

    # `construction_toolsets` unwraps to the agent underneath, even during an override.
    wrapper = WrapperAgent(agent)
    with agent.override(toolsets=[overriding]):
        assert list(wrapper.toolsets)[1:] == [overriding]
        assert [toolset.id for toolset in construction_toolsets(wrapper)] == ['<agent>', 'registered']

    # Any other `AbstractAgent` has nothing to subtract -- it supports neither overrides nor
    # decorator registration -- so its own `toolsets` is already the answer. That is why this is a
    # function rather than a hook every implementation would have to answer.
    assert list(construction_toolsets(_ToolsetOnlyAgent([registered]))) == [registered]


def test_override_tools():
    def foo() -> str:
        return 'Hello from foo'

    def bar() -> str:
        return 'Hello from bar'

    available_tools: list[list[str]] = []

    async def prepare_tools(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        nonlocal available_tools
        available_tools.append([tool_def.name for tool_def in tool_defs])
        return tool_defs

    agent = Agent('test', tools=[foo], capabilities=[PrepareTools(prepare_tools)])

    result = agent.run_sync('Hello')
    assert available_tools[-1] == snapshot(['foo'])
    assert result.output == snapshot('{"foo":"Hello from foo"}')

    with agent.override(tools=[bar]):
        result = agent.run_sync('Hello')
    assert available_tools[-1] == snapshot(['bar'])
    assert result.output == snapshot('{"bar":"Hello from bar"}')

    with agent.override(tools=[]):
        result = agent.run_sync('Hello')
    assert available_tools[-1] == snapshot([])
    assert result.output == snapshot('success (no tool calls)')


def test_toolset_factory():
    toolset = FunctionToolset()

    @toolset.tool_plain
    def foo() -> str:
        return 'Hello from foo'

    prepared_tool_names: list[str] = []

    async def prepare_tools(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        nonlocal prepared_tool_names
        prepared_tool_names = [tool_def.name for tool_def in tool_defs]
        return tool_defs

    toolset_creation_counts: dict[str, int] = defaultdict(int)

    def via_toolsets_arg(ctx: RunContext) -> AbstractToolset:
        nonlocal toolset_creation_counts
        toolset_creation_counts['via_toolsets_arg'] += 1
        return toolset.prefixed('via_toolsets_arg')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('via_toolsets_arg_foo')])
        elif len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('via_toolset_decorator_foo')])
        else:
            return ModelResponse(parts=[TextPart('Done')])

    agent = Agent(FunctionModel(respond), toolsets=[via_toolsets_arg], capabilities=[PrepareTools(prepare_tools)])

    @agent.toolset
    def via_toolset_decorator(ctx: RunContext) -> AbstractToolset:
        nonlocal toolset_creation_counts
        toolset_creation_counts['via_toolset_decorator'] += 1
        return toolset.prefixed('via_toolset_decorator')

    @agent.toolset(per_run_step=False)
    async def via_toolset_decorator_for_entire_run(ctx: RunContext) -> AbstractToolset:
        nonlocal toolset_creation_counts
        toolset_creation_counts['via_toolset_decorator_for_entire_run'] += 1
        return toolset.prefixed('via_toolset_decorator_for_entire_run')

    run_result = agent.run_sync('Hello')

    assert run_result._state.run_step == 3  # pyright: ignore[reportPrivateUsage]
    assert len(prepared_tool_names) == 3
    assert toolset_creation_counts == snapshot(
        defaultdict(int, {'via_toolsets_arg': 3, 'via_toolset_decorator': 3, 'via_toolset_decorator_for_entire_run': 1})
    )


def test_adding_tools_during_run():
    toolset = FunctionToolset()

    def foo() -> str:
        return 'Hello from foo'

    @toolset.tool_plain
    def add_foo_tool() -> str:
        toolset.add_function(foo)
        return 'foo tool added'

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('add_foo_tool')])
        elif len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('foo')])
        else:
            return ModelResponse(parts=[TextPart('Done')])

    agent = Agent(FunctionModel(respond), toolsets=[toolset])
    result = agent.run_sync('Add the foo tool and run it')
    assert result.output == snapshot('Done')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Add the foo tool and run it',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='add_foo_tool', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=57, output_tokens=2),
                model_name='function:respond:',
                model_id='function:function:respond:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='add_foo_tool',
                        content='foo tool added',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    ),
                    ToolAvailabilityDeltaPart(tools_added=['foo']),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='foo', tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=67, output_tokens=4),
                model_name='function:respond:',
                model_id='function:function:respond:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foo',
                        content='Hello from foo',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done')],
                usage=RequestUsage(input_tokens=70, output_tokens=5),
                model_name='function:respond:',
                model_id='function:function:respond:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
def test_prepare_output_tools():
    @dataclass
    class AgentDeps:
        plan_presented: bool = False

    async def present_plan(ctx: RunContext[AgentDeps], plan: str) -> str:
        """
        Present the plan to the user.
        """
        ctx.deps.plan_presented = True
        return plan

    async def run_sql(ctx: RunContext[AgentDeps], purpose: str, query: str) -> str:
        """
        Run an SQL query.
        """
        return 'SQL query executed successfully'

    async def only_if_plan_presented(
        ctx: RunContext[AgentDeps], tool_defs: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        return tool_defs if ctx.deps.plan_presented else []

    agent = Agent(
        model='test',
        deps_type=AgentDeps,
        tools=[present_plan],
        output_type=[ToolOutput(run_sql, name='run_sql')],
        capabilities=[PrepareOutputTools(only_if_plan_presented)],
    )

    result = agent.run_sync('Hello', deps=AgentDeps())
    assert result.output == snapshot('SQL query executed successfully')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='present_plan',
                        args={'plan': 'a'},
                        tool_call_id=IsStr(),
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=5),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='present_plan',
                        content='a',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='run_sql',
                        args={'purpose': 'a', 'query': 'a'},
                        tool_call_id=IsStr(),
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=52, output_tokens=12),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='run_sql',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_prepare_output_tools_receives_output_max_retries():
    """Regression for the bug surfaced in #4745 / #4859 design discussion: the
    `prepare_output_tools` callable must see `ctx.max_retries == max_output_retries`,
    not the function-tool retry budget. Also verifies `ctx.retry` advances per output retry
    and that per-tool retry counts in `ctx.retries` propagate (matching `prepare_tools`).
    """
    seen_retries: list[int] = []
    seen_max_retries: list[int] = []
    seen_per_tool_retries: list[int] = []

    target_retries = 3

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools
        # Always return the same output; the validator drives retries.
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"a": 1, "b": "foo"}')])

    async def prep(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        seen_retries.append(ctx.retry)
        seen_max_retries.append(ctx.max_retries)
        seen_per_tool_retries.append(ctx.retries.get(tool_defs[0].name, 0))
        return tool_defs

    agent = Agent(
        FunctionModel(return_model),
        output_type=Foo,
        # tool retry budget — different from output, must NOT leak into prep ctx
        retries={'output': target_retries, 'tools': 1},
        capabilities=[PrepareOutputTools(prep)],
    )

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Foo) -> Foo:
        if ctx.retry == target_retries:
            return o
        raise ModelRetry(f'Retry {ctx.retry}')

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)

    # `prep` runs once per step (= target_retries + 1 calls). Each call should see the
    # OUTPUT retry budget, never the tool retry budget (`retries=1`).
    assert seen_max_retries == [target_retries] * (target_retries + 1)
    assert seen_retries == [0, 1, 2, 3]
    # Per-tool retry counts populated by `for_run_step` propagate too — matching
    # what `prepare_tools` sees on the function-tool side.
    assert seen_per_tool_retries == [0, 1, 2, 3]


def test_prepare_output_tools_sees_run_level_output_retries_override():
    """`prepare_output_tools` sees the run-level output retry override on `ctx.max_retries`,
    not the agent-level default — so capability hooks observe the same budget the run will enforce.

    Regression for https://github.com/pydantic/pydantic-ai/pull/5075#discussion_r3170685538.
    """
    seen_max_retries: list[int] = []

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"a": 1, "b": "foo"}')])

    async def prep(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        seen_max_retries.append(ctx.max_retries)
        return tool_defs

    agent = Agent(
        FunctionModel(return_model),
        output_type=Foo,
        retries={'output': 5},
        capabilities=[PrepareOutputTools(prep)],
    )

    result = agent.run_sync('Hello', retries={'output': 2})
    assert isinstance(result.output, Foo)
    # Hook sees run-level override (2), not the agent-level default (5).
    assert seen_max_retries == [2]


def test_set_mcp_sampling_model():
    try:
        from fastmcp.client.transports import StdioTransport

        from pydantic_ai.mcp import MCPToolset
    except ImportError:  # pragma: lax no cover
        pytest.skip('mcp is not installed')

    test_model = TestModel()
    transport = StdioTransport(command='python', args=['-m', 'tests.mcp_server'])
    server1 = MCPToolset(transport)
    server2 = MCPToolset(transport, sampling_model=test_model)
    toolset = CombinedToolset([server1, PrefixedToolset(server2, 'prefix')])
    agent = Agent(None, toolsets=[toolset])

    with pytest.raises(UserError, match=re.escape('No sampling model provided and no model set on the agent.')):
        agent.set_mcp_sampling_model()
    assert server1.sampling_model is None
    assert server2.sampling_model is test_model

    def _callback(toolset: MCPToolset) -> Any:
        # Probe fastmcp's private session-kwargs to confirm the client's sampling callback was
        # rewired alongside the public `sampling_model` attribute.
        return toolset.client._session_kwargs.get('sampling_callback')  # pyright: ignore[reportPrivateUsage]

    agent.model = test_model
    agent.set_mcp_sampling_model()
    assert server1.sampling_model is test_model
    assert server2.sampling_model is test_model
    assert _callback(server1) is not None
    assert _callback(server2) is not None

    function_model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Hello')]))
    with agent.override(model=function_model):
        agent.set_mcp_sampling_model()
        assert server1.sampling_model is function_model
        assert server2.sampling_model is function_model

    function_model2 = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart('Goodbye')]))
    agent.set_mcp_sampling_model(function_model2)
    assert server1.sampling_model is function_model2
    assert server2.sampling_model is function_model2

    agent.model = 'test'
    agent.set_mcp_sampling_model()
    assert isinstance(server1.sampling_model, TestModel)
    assert server1.sampling_model.model_name == 'test'
    assert server2.sampling_model is server1.sampling_model

    class StaticModelCapability(AbstractCapability[None]):
        def get_model(self) -> str:
            return 'test'

    static_agent = Agent(None, capabilities=[StaticModelCapability()], deps_type=type(None), toolsets=[toolset])
    static_agent.set_mcp_sampling_model()
    assert isinstance(server1.sampling_model, TestModel)
    assert server1.sampling_model.model_name == 'test'
    assert server2.sampling_model is server1.sampling_model


async def test_explicit_context_manager():
    try:
        from fastmcp.client.transports import FastMCPTransport

        from pydantic_ai.mcp import MCPToolset
        from tests.mcp_server import mcp as mcp_server
    except ImportError:  # pragma: lax no cover
        pytest.skip('mcp is not installed')

    server1 = MCPToolset(FastMCPTransport(mcp_server), init_timeout=READINESS_WAIT_TIMEOUT)
    server2 = MCPToolset(FastMCPTransport(mcp_server), init_timeout=READINESS_WAIT_TIMEOUT)
    toolset = CombinedToolset([server1, PrefixedToolset(server2, 'prefix')])
    agent = Agent('test', toolsets=[toolset])

    async with agent:
        assert server1.is_running
        assert server2.is_running

        async with agent:
            assert server1.is_running
            assert server2.is_running


async def test_implicit_context_manager():
    try:
        from fastmcp.client.transports import FastMCPTransport

        from pydantic_ai.mcp import MCPToolset
        from tests.mcp_server import mcp as mcp_server
    except ImportError:  # pragma: lax no cover
        pytest.skip('mcp is not installed')

    server1 = MCPToolset(FastMCPTransport(mcp_server), init_timeout=READINESS_WAIT_TIMEOUT)
    server2 = MCPToolset(FastMCPTransport(mcp_server), init_timeout=READINESS_WAIT_TIMEOUT)
    toolset = CombinedToolset([server1, PrefixedToolset(server2, 'prefix')])
    agent = Agent('test', toolsets=[toolset])

    async with agent.iter(user_prompt='Hello'):
        assert server1.is_running
        assert server2.is_running


def test_parallel_mcp_calls():
    try:
        from fastmcp.client.transports import FastMCPTransport

        from pydantic_ai.mcp import MCPToolset
        from tests.mcp_server import mcp as mcp_server
    except ImportError:  # pragma: lax no cover
        pytest.skip('mcp is not installed')

    async def call_tools_parallel(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_none'),
                    ToolCallPart(tool_name='get_multiple_items'),
                ]
            )
        else:
            return ModelResponse(parts=[TextPart('finished')])

    server = MCPToolset(FastMCPTransport(mcp_server), init_timeout=READINESS_WAIT_TIMEOUT)
    agent = Agent(FunctionModel(call_tools_parallel), toolsets=[server])
    result = agent.run_sync('call tools in parallel')
    assert result.output == snapshot('finished')


async def test_parallel_tool_exception_cancels_sibling_tasks():
    """Non-CancelledError exceptions during parallel tool execution must cancel sibling tasks.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/4423.
    Previously only asyncio.CancelledError triggered cleanup; any other exception
    left the remaining tasks running as orphaned asyncio tasks.
    """
    slow_tool_started = asyncio.Event()
    slow_tool_cancelled = asyncio.Event()

    async def call_two_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='fast_failing_tool'),
                ToolCallPart(tool_name='slow_tool'),
            ]
        )

    agent = Agent(FunctionModel(call_two_tools))

    @agent.tool_plain
    async def fast_failing_tool() -> str:
        # Yield control so slow_tool can start, then raise.
        await asyncio.sleep(0)
        raise RuntimeError('boom')

    @agent.tool_plain
    async def slow_tool() -> str:
        slow_tool_started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            slow_tool_cancelled.set()
            raise
        return 'done'  # pragma: no cover

    with no_leaked_tasks():
        with pytest.raises(RuntimeError, match='boom'):
            await agent.run('call tools')

        # Give the event loop a moment to process cancellations.
        await asyncio.sleep(0)

        # The slow tool must have started (confirming both tasks ran in parallel).
        assert slow_tool_started.is_set(), 'slow_tool never started — not running in parallel'
        # The slow tool must have been cancelled when fast_failing_tool raised.
        assert slow_tool_cancelled.is_set(), 'slow_tool was not cancelled after RuntimeError'


async def test_parallel_tool_outer_cancellation_only_cancels_pending_tool_tasks():
    """Outer cancellation can arrive after one parallel tool task has already finished.

    The cleanup path should skip finished tasks and cancel only sibling tasks that are
    still pending.
    """
    completed_tool_finished = asyncio.Event()
    pending_tool_started = asyncio.Event()
    pending_tool_cancelled = asyncio.Event()

    async def call_two_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='completed_tool'),
                ToolCallPart(tool_name='pending_tool'),
            ]
        )

    agent = Agent(FunctionModel(call_two_tools))

    @agent.tool_plain
    async def completed_tool() -> str:
        completed_tool_finished.set()
        return 'done'

    @agent.tool_plain
    async def pending_tool() -> str:
        pending_tool_started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            pending_tool_cancelled.set()
            raise
        return 'done'  # pragma: no cover

    task = asyncio.create_task(agent.run('call tools'))
    await asyncio.wait_for(completed_tool_finished.wait(), timeout=READINESS_WAIT_TIMEOUT)
    await asyncio.wait_for(pending_tool_started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert pending_tool_cancelled.is_set()


async def test_wrap_run_readiness_wait_cancels_wrapper_task_on_outer_cancellation():
    """Outer cancellation while waiting for `wrap_run` readiness should clean up the wrapper task.

    Target boundary: `Agent.iter()` creates `_wrap.task` and `_ready_waiter`, then waits for
    `asyncio.wait({_ready_waiter, _wrap.task}, return_when=asyncio.FIRST_COMPLETED)`.
    The test should cancel the parent task while that wait is pending, then assert the
    capability's `wrap_run` cleanup has completed before cancellation returns.
    """

    cleanup_finished = asyncio.Event()
    started = asyncio.Event()
    never_finishes = asyncio.Future[AgentRunResult[Any]]()

    class WrapRunCapability(AbstractCapability):
        async def wrap_run(self, ctx: RunContext, *, handler: WrapRunHandler) -> AgentRunResult[Any]:
            try:
                started.set()
                return await never_finishes
            finally:
                cleanup_finished.set()

    agent = Agent(TestModel(), capabilities=[WrapRunCapability()])

    task = asyncio.create_task(agent.run('test'))
    await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_finished.is_set()


async def test_run_handoff_survives_absorbed_cancellation():
    """Outer cancellation must not deadlock the run when the wrapped run absorbs it (#6422).

    Under Temporal's cooperative activity cancellation (`WAIT_CANCELLATION_COMPLETED`), a
    durable step inside `before_run` can swallow the injected `CancelledError` and return
    normally. `_do_run` then proceeds to `await _run_done`, which the cancelled caller never
    sets on the drain path — so unless the handoff cleanup unblocks it before draining
    `_wrap.task`, the run task deadlocks forever. Here a `before_run` that absorbs one
    cancellation simulates that survivor condition without a Temporal dependency.
    """

    in_flight = asyncio.Event()

    class SwallowCancelBeforeRun(AbstractCapability):
        async def before_run(self, ctx: RunContext) -> None:
            in_flight.set()
            try:
                await asyncio.Event().wait()  # the in-flight "durable step"
            except asyncio.CancelledError:
                pass  # step completed successfully; cancellation consumed

    agent = Agent(TestModel(), capabilities=[SwallowCancelBeforeRun()])

    task = asyncio.create_task(agent.run('test'))
    await asyncio.wait_for(in_flight.wait(), timeout=READINESS_WAIT_TIMEOUT)

    task.cancel()
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=READINESS_WAIT_TIMEOUT)
    except asyncio.CancelledError:
        # Expected: the swallow is on the child `before_run`/wrap task, not the run task, so the run
        # task's own cancellation still unwinds it and the run ends cancelled — contrast the streaming
        # sibling, where the model consumes the cancel on the run task itself and the run completes.
        pass
    except TimeoutError:  # pragma: no cover
        # This branch and the `else` below fail only on regression.
        pytest.fail('deadlock: run task still pending after cancellation (#6422)')
    else:  # pragma: no cover
        pytest.fail('run completed instead of ending cancelled')


async def test_run_cancelled_at_any_point_leaves_no_task_behind():
    """Cancelling a run at any point of its lifecycle must not leave a task it started pending.

    On Python 3.11, draining the finished `_ready_waiter` yields to the event loop, so a cancellation
    can land after `_do_run` has parked on `_run_done.wait()`, which only the error path's cleanup
    unblocks. See https://github.com/pydantic/pydantic-ai/issues/13716.
    """
    agent = Agent(TestModel())

    await assert_cancellation_leaks_no_tasks(lambda: agent.run('test'))


async def test_streaming_handoff_survives_absorbed_cancellation():
    """Streaming counterpart of #6422: model request survives cancellation without deadlock.

    When the model request is in flight and absorbs the injected `CancelledError` before
    completing — the documented behavior of Temporal's cooperative activity cancellation, as
    routed through `model.request_stream` — `_streaming_handler` is left parked on
    `stream_done.wait()`. Unless the handoff cleanup sets `stream_done` before draining
    `wrap.task`, the run task deadlocks. `SwallowOneCancelModel` reproduces that at the
    `request_stream` await boundary.
    """

    in_flight = asyncio.Event()

    class SwallowOneCancelModel(WrapperModel):
        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext[Any] | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            in_flight.set()
            try:
                await asyncio.Event().wait()  # the in-flight model request ("activity")
            except asyncio.CancelledError:
                pass  # activity completed successfully; cancellation consumed
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as streamed_response:
                yield streamed_response

    async def event_stream_handler(ctx: RunContext, events: AsyncIterable[AgentStreamEvent]) -> None:
        # The model absorbs the cancel and completes, so the run completes and the handler does run.
        async for _ in events:
            pass

    agent = Agent(SwallowOneCancelModel(TestModel()))

    with capture_run_messages() as messages:
        task = asyncio.create_task(agent.run('hello', event_stream_handler=event_stream_handler))
        await asyncio.wait_for(in_flight.wait(), timeout=READINESS_WAIT_TIMEOUT)

        task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=READINESS_WAIT_TIMEOUT)
        except TimeoutError:
            # fails only on regression
            pytest.fail('deadlock: run task still pending after cancellation (#6422)')  # pragma: no cover
        except asyncio.CancelledError:
            # The continuation composite opens each segment lazily on the consumer/run task, so the
            # model consumes the injected cancellation on the run task itself and completes normally
            # (faithful to Temporal `WAIT_CANCELLATION_COMPLETED`). The level-triggered backstop then
            # re-asserts the still-pending cancellation at the next step boundary: cancellation
            # always cancels...
            pass
        else:  # pragma: no cover
            # Fails only on regression.
            pytest.fail('run completed instead of ending cancelled')

    # ...and never discards completed work: the absorbed cancel means the model request
    # completed, so its response must be recorded before the cancellation propagates.
    assert [type(m).__name__ for m in messages] == ['ModelRequest', 'ModelResponse']


async def test_run_stream_events_aclose_survives_absorbed_cancellation():
    """`run_stream_events` teardown must not deadlock when the run survives cancellation (#6422).

    `_RunStreamEventsIterator.aclose()` cancels the background run and drains it, relying on the
    cancellation to unblock a run parked pushing an event into the zero-buffer stream. If an inline
    tool absorbs the injected `CancelledError` and completes (Temporal's cooperative cancellation),
    the run resumes and the internal handler blocks forever on the next `send` — unless the receive
    end is closed before the drain. Unlike the streaming/run-level handoffs, the survivor here is
    directly on the run task rather than a child wrapper task.
    """

    tool_in_flight = asyncio.Event()

    agent = Agent(TestModel(call_tools=['swallow_tool']))

    @agent.tool_plain
    async def swallow_tool() -> str:
        tool_in_flight.set()
        try:
            await asyncio.Event().wait()  # the in-flight "durable step"
        except asyncio.CancelledError:
            pass  # step completed successfully; cancellation consumed
        return 'done'

    async def consume() -> None:
        async with agent.run_stream_events('hello') as events:
            async for _ in events:
                pass  # naturally blocks once the tool parks (no further events until it returns)

    task = asyncio.create_task(consume())
    await asyncio.wait_for(tool_in_flight.wait(), timeout=READINESS_WAIT_TIMEOUT)

    task.cancel()
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=READINESS_WAIT_TIMEOUT)
    except asyncio.CancelledError:
        pass  # expected: teardown completed and the run ended cancelled
    except TimeoutError:  # pragma: no cover
        # Fails only on regression.
        pytest.fail('deadlock: run_stream_events teardown still pending after cancellation (#6422)')


async def test_parallel_tool_outer_cancellation_waits_for_tool_cleanup():
    """Outer cancellation during parallel tool execution should await cancelled tool cleanup.

    Target boundary: parallel tool execution creates one task per tool call and waits with
    `asyncio.wait(...)`. The cancel handler must drain those tasks so each tool's `finally`
    runs before the parent function exits; otherwise cleanup races against the parent
    unwinding.
    """
    started = asyncio.Event()
    cleanup_started = asyncio.Event()
    cleanup_can_finish = asyncio.Event()
    cleanup_finished = asyncio.Event()

    async def call_two_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='slow_tool_a'),
                ToolCallPart(tool_name='slow_tool_b'),
            ]
        )

    agent = Agent(FunctionModel(call_two_tools))

    @agent.tool_plain
    async def slow_tool_a() -> str:
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            cleanup_started.set()
            await cleanup_can_finish.wait()
            cleanup_finished.set()
        return 'done'  # pragma: no cover

    @agent.tool_plain
    async def slow_tool_b() -> str:
        await asyncio.sleep(10)
        return 'done'  # pragma: no cover

    task = asyncio.create_task(agent.run('call tools'))
    await asyncio.wait_for(started.wait(), timeout=READINESS_WAIT_TIMEOUT)

    task.cancel()

    await asyncio.wait_for(cleanup_started.wait(), timeout=READINESS_WAIT_TIMEOUT)
    assert not task.done()
    cleanup_can_finish.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_finished.is_set()


@pytest.mark.parametrize('mode', ['argument', 'contextmanager'])
def test_sequential_calls(mode: Literal['argument', 'contextmanager']):
    """Test that tool calls are executed correctly when a `sequential` tool is present in the call."""

    async def call_tools_sequential(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='call_first'),
                ToolCallPart(tool_name='call_first'),
                ToolCallPart(tool_name='call_first'),
                ToolCallPart(tool_name='call_first'),
                ToolCallPart(tool_name='call_first'),
                ToolCallPart(tool_name='call_first'),
                ToolCallPart(tool_name='increment_integer_holder'),
                ToolCallPart(tool_name='requires_approval', tool_call_id='requires_approval'),
                ToolCallPart(tool_name='call_second'),
                ToolCallPart(tool_name='call_second'),
                ToolCallPart(tool_name='call_second'),
                ToolCallPart(tool_name='call_second'),
                ToolCallPart(tool_name='call_second'),
                ToolCallPart(tool_name='call_second'),
                ToolCallPart(tool_name='call_second'),
            ]
        )

    sequential_toolset = FunctionToolset()

    integer_holder: int = 1

    @sequential_toolset.tool_plain
    def call_first():
        nonlocal integer_holder
        assert integer_holder == 1

    @sequential_toolset.tool_plain(sequential=mode == 'argument')
    def increment_integer_holder():
        nonlocal integer_holder
        integer_holder = 2

    @sequential_toolset.tool_plain
    def requires_approval():
        from pydantic_ai.exceptions import ApprovalRequired

        raise ApprovalRequired()

    @sequential_toolset.tool_plain
    def call_second():
        nonlocal integer_holder
        assert integer_holder == 2

    agent = Agent(
        FunctionModel(call_tools_sequential), toolsets=[sequential_toolset], output_type=[str, DeferredToolRequests]
    )

    user_prompt = 'call a lot of tools'

    if mode == 'contextmanager':
        with agent.parallel_tool_call_execution_mode('sequential'):
            result = agent.run_sync(user_prompt)
    else:
        result = agent.run_sync(user_prompt)

    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='requires_approval', tool_call_id=IsStr())],
            validated_args={'requires_approval': {}},
        )
    )
    assert integer_holder == 2


@pytest.mark.parametrize('end_strategy', ['graceful', 'exhaustive'])
async def test_sequential_mode_runs_async_tool_calls_one_at_a_time(end_strategy: EndStrategy):
    """Run-scoped `'sequential'` mode runs an async tool that yields to completion before the next call starts."""
    log: list[str] = []

    def call_two_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='first'), ToolCallPart(tool_name='second')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(call_two_tools), end_strategy=end_strategy)

    @agent.tool_plain
    async def first() -> None:
        log.append('first started')
        await asyncio.sleep(0)
        log.append('first finished')

    @agent.tool_plain
    async def second() -> None:
        log.append('second started')

    with agent.parallel_tool_call_execution_mode('sequential'):
        result = await agent.run('call tools')

    assert result.output == 'done'
    assert log == ['first started', 'first finished', 'second started']


def test_toolsets():
    toolset = FunctionToolset()

    @toolset.tool_plain
    def foo() -> str:
        return 'Hello from foo'  # pragma: no cover

    agent = Agent('test', toolsets=[toolset])
    assert toolset in agent.toolsets

    other_toolset = FunctionToolset()
    with agent.override(toolsets=[other_toolset]):
        assert other_toolset in agent.toolsets
        assert toolset not in agent.toolsets


async def test_wrapper_agent():
    foo_toolset = FunctionToolset()

    @foo_toolset.tool_plain
    def foo() -> str:
        return 'Hello from foo'  # pragma: no cover

    test_model = TestModel()
    agent = Agent(
        test_model,
        system_prompt='You are a wrapped agent',
        toolsets=[foo_toolset],
        output_type=Foo,
        validation_context={'tenant': 'acme'},
    )
    wrapper_agent = WrapperAgent(agent)
    assert wrapper_agent.validation_context == agent.validation_context == {'tenant': 'acme'}
    assert [p.content for p in await wrapper_agent.system_prompt_parts()] == ['You are a wrapped agent']
    assert wrapper_agent.toolsets == agent.toolsets
    assert wrapper_agent.model == agent.model
    assert wrapper_agent.name == agent.name
    wrapper_agent.name = 'wrapped'
    assert wrapper_agent.name == 'wrapped'
    assert wrapper_agent.description == agent.description
    wrapper_agent.description = 'wrapped description'
    assert wrapper_agent.description == 'wrapped description'
    # `render_description` is `Agent`-only; setting via `wrapper_agent.description` mutates the wrapped agent.
    assert agent.render_description() == 'wrapped description'
    assert wrapper_agent.output_type == agent.output_type
    assert wrapper_agent.event_stream_handler == agent.event_stream_handler
    assert wrapper_agent.root_capability is agent.root_capability
    assert wrapper_agent.output_json_schema() == snapshot(
        {
            'type': 'object',
            'properties': {'a': {'title': 'A', 'type': 'integer'}, 'b': {'title': 'B', 'type': 'string'}},
            'title': 'Foo',
            'required': ['a', 'b'],
        }
    )
    assert wrapper_agent.output_json_schema(output_type=str) == snapshot({'type': 'string'})

    bar_toolset = FunctionToolset()

    @bar_toolset.tool_plain
    def bar() -> str:
        return 'Hello from bar'

    with wrapper_agent.override(toolsets=[bar_toolset]):
        async with wrapper_agent:
            async with wrapper_agent.iter(user_prompt='Hello') as run:
                async for _ in run:
                    pass

    assert run.result is not None
    assert run.result.output == snapshot(Foo(a=0, b='a'))
    assert test_model.last_model_request_parameters is not None
    assert [t.name for t in test_model.last_model_request_parameters.function_tools] == snapshot(['bar'])


def test_wrapper_agent_validation_context_defaults_to_none():
    class CustomAgent(WrapperAgent[object, str]):
        def _get_validation_context(self) -> Any | Callable[[RunContext[object]], Any]: return AbstractAgent._get_validation_context(self)  # fmt: skip  # pragma: no branch

    wrapper = WrapperAgent(WrapperAgent(CustomAgent(Agent('test', deps_type=object))))

    assert wrapper.validation_context is None


async def test_abstract_agent_system_prompt_parts_default_is_empty():
    """A custom `AbstractAgent` subclass that doesn't resolve system prompts inherits an empty default.

    `Agent` and `WrapperAgent` both override `system_prompt_parts`, so the base default is only reached
    by a third-party subclass; call it directly on an agent to pin that documented behavior.
    """
    agent = Agent('test')
    assert await AbstractAgent.system_prompt_parts(agent) == []


async def test_thinking_only_response_retry():
    """Test that thinking-only responses trigger a retry mechanism."""

    call_count = 0

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            # First call: return thinking-only response
            return ModelResponse(
                parts=[ThinkingPart(content='Let me think about this...')],
                model_name='thinking-test-model',
            )
        else:
            # Second call: return proper response
            return ModelResponse(
                parts=[TextPart(content='Final answer')],
                model_name='thinking-test-model',
            )

    model = FunctionModel(model_function)
    agent = Agent(model, instructions='You are a helpful assistant.')

    result = await agent.run('Hello')

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ThinkingPart(content='Let me think about this...')],
                usage=RequestUsage(input_tokens=51, output_tokens=6),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please return text.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                instructions='You are a helpful assistant.',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Final answer')],
                usage=RequestUsage(input_tokens=55, output_tokens=8),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_retry_message_no_tools():
    """Test that thinking-only retry message does not suggest 'call a tool' when no function tools are registered."""
    call_count = 0

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            return ModelResponse(parts=[ThinkingPart(content='thinking...')])
        else:
            return ModelResponse(parts=[TextPart(content='result')])

    agent = Agent(FunctionModel(model_function))
    result = await agent.run('Hello')

    assert result.output == 'result'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ThinkingPart(content='thinking...')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please return text.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='result')],
                usage=RequestUsage(input_tokens=55, output_tokens=3),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_thinking_only_response_retry_with_tool_output():
    """Test that thinking-only responses retry with tool-output guidance when text output is not allowed."""
    call_count = 0

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        assert info.output_tools is not None

        if call_count == 1:
            return ModelResponse(parts=[ThinkingPart(content='thinking...')])
        else:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"a": 1, "b": "ok"}')])

    result = await Agent(FunctionModel(model_function), output_type=ToolOutput(Foo)).run('Hello')

    assert result.output == Foo(a=1, b='ok')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ThinkingPart(content='thinking...')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please include your response in a tool call.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result', args='{"a": 1, "b": "ok"}', tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=60, output_tokens=9),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id=IsStr(),
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_thinking_only_response_after_tool_call_retries():
    """Text returned alongside a tool call is not reused as output when a later response is thinking-only.

    Such text typically announces the tool call rather than concluding the run, so the model is
    asked for a fresh text response instead.
    """
    call_count = 0

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1

        if call_count == 1:
            # First call: return text alongside a tool call
            return ModelResponse(
                parts=[
                    TextPart(content="I'll save your progress."),
                    ToolCallPart(tool_name='save_progress', args='{"data": "test"}'),
                ],
            )
        elif call_count == 2:
            # Second call (after tool return): return thinking-only
            return ModelResponse(
                parts=[ThinkingPart(content='Nothing more to say.')],
            )
        else:
            # Third call (after the retry prompt): return the actual output
            return ModelResponse(parts=[TextPart(content='Your progress is saved.')])

    agent = Agent(FunctionModel(model_function))

    @agent.tool_plain
    def save_progress(data: str) -> str:
        return 'saved'

    result = await agent.run('Hello')

    assert result.output == 'Your progress is saved.'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    TextPart(content="I'll save your progress."),
                    ToolCallPart(
                        tool_name='save_progress',
                        args='{"data": "test"}',
                        tool_call_id=IsStr(),
                    ),
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=10),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='save_progress',
                        content='saved',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ThinkingPart(content='Nothing more to say.')],
                usage=RequestUsage(input_tokens=52, output_tokens=15),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='Please return text or call a tool.',
                        retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Your progress is saved.')],
                usage=RequestUsage(input_tokens=60, output_tokens=20),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


@pytest.mark.parametrize('serialize_history', [False, True])
async def test_hitl_tool_approval(serialize_history: bool):
    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='create_file',
                        args={'path': 'new_file.py', 'content': 'print("Hello, world!")'},
                        tool_call_id='create_file',
                    ),
                    ToolCallPart(
                        tool_name='delete_file', args={'path': 'ok_to_delete.py'}, tool_call_id='ok_to_delete'
                    ),
                    ToolCallPart(
                        tool_name='delete_file', args={'path': 'never_delete.py'}, tool_call_id='never_delete'
                    ),
                ]
            )
        else:
            return ModelResponse(parts=[TextPart('Done!')])

    model = FunctionModel(model_function)

    agent = Agent(model, output_type=[str, DeferredToolRequests])
    deleted_files: list[str] = []

    @agent.tool_plain(requires_approval=True)
    def delete_file(path: str) -> str:
        deleted_files.append(path)
        return f'File {path!r} deleted'

    @agent.tool_plain
    def create_file(path: str, content: str) -> str:
        return f'File {path!r} created with content: {content}'

    result = await agent.run('Create new_file.py and delete ok_to_delete.py and never_delete.py')
    assert deleted_files == []
    messages = result.all_messages()
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Create new_file.py and delete ok_to_delete.py and never_delete.py',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='create_file',
                        args={'path': 'new_file.py', 'content': 'print("Hello, world!")'},
                        tool_call_id='create_file',
                    ),
                    ToolCallPart(
                        tool_name='delete_file', args={'path': 'ok_to_delete.py'}, tool_call_id='ok_to_delete'
                    ),
                    ToolCallPart(
                        tool_name='delete_file', args={'path': 'never_delete.py'}, tool_call_id='never_delete'
                    ),
                ],
                usage=RequestUsage(input_tokens=60, output_tokens=23),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='create_file',
                        content='File \'new_file.py\' created with content: print("Hello, world!")',
                        tool_call_id='create_file',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
        ]
    )
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[
                ToolCallPart(tool_name='delete_file', args={'path': 'ok_to_delete.py'}, tool_call_id='ok_to_delete'),
                ToolCallPart(tool_name='delete_file', args={'path': 'never_delete.py'}, tool_call_id='never_delete'),
            ],
            validated_args={'ok_to_delete': {'path': 'ok_to_delete.py'}, 'never_delete': {'path': 'never_delete.py'}},
        )
    )

    if serialize_history:
        messages = ModelMessagesTypeAdapter.validate_json(result.all_messages_json())
        assert messages == result.all_messages()

    result = await agent.run(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(
            approvals={'ok_to_delete': True, 'never_delete': ToolDenied('File cannot be deleted')},
        ),
    )
    assert deleted_files == ['ok_to_delete.py']
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Create new_file.py and delete ok_to_delete.py and never_delete.py',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='create_file',
                        args={'path': 'new_file.py', 'content': 'print("Hello, world!")'},
                        tool_call_id='create_file',
                    ),
                    ToolCallPart(
                        tool_name='delete_file', args={'path': 'ok_to_delete.py'}, tool_call_id='ok_to_delete'
                    ),
                    ToolCallPart(
                        tool_name='delete_file', args={'path': 'never_delete.py'}, tool_call_id='never_delete'
                    ),
                ],
                usage=RequestUsage(input_tokens=60, output_tokens=23),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='create_file',
                        content='File \'new_file.py\' created with content: print("Hello, world!")',
                        tool_call_id='create_file',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='delete_file',
                        content="File 'ok_to_delete.py' deleted",
                        tool_call_id='ok_to_delete',
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        tool_name='delete_file',
                        content='File cannot be deleted',
                        tool_call_id='never_delete',
                        timestamp=IsDatetime(),
                        outcome='denied',
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done!')],
                usage=RequestUsage(input_tokens=78, output_tokens=24),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.output == snapshot('Done!')

    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='delete_file',
                        content="File 'ok_to_delete.py' deleted",
                        tool_call_id='ok_to_delete',
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        tool_name='delete_file',
                        content='File cannot be deleted',
                        tool_call_id='never_delete',
                        timestamp=IsDatetime(),
                        outcome='denied',
                    ),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done!')],
                usage=RequestUsage(input_tokens=78, output_tokens=24),
                model_name='function:model_function:',
                model_id='function:function:model_function:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_run_with_deferred_tool_results_errors():
    agent = Agent('test')

    message_history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content=['Hello', 'world'])])]

    with pytest.raises(
        UserError,
        match=re.escape('Tool call results were provided, but the message history does not contain a `ModelResponse`.'),
    ):
        await agent.run(
            'Hello again',
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(approvals={'create_file': True}),
        )

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[TextPart(content='Hello to you too!')]),
    ]

    with pytest.raises(
        UserError,
        match=re.escape(
            'Tool call results were provided, but the message history does not contain any unprocessed tool calls.'
        ),
    ):
        await agent.run(
            'Hello again',
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(approvals={'create_file': True}),
        )

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[ToolCallPart(tool_name='say_hello')]),
    ]

    with pytest.raises(
        UserError,
        match=re.escape('Cannot provide a new user prompt when the message history contains unprocessed tool calls.'),
    ):
        await agent.run('Hello', message_history=message_history)

    with pytest.raises(
        UserError, match=re.escape('Tool call results need to be provided for all deferred tool calls.')
    ):
        await agent.run(
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(),
        )

    with pytest.raises(
        UserError, match=re.escape('Tool call results were provided, but the message history is empty.')
    ):
        await agent.run(
            'Hello again',
            deferred_tool_results=DeferredToolResults(approvals={'create_file': True}),
        )

    message_history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name='run_me', tool_call_id='run_me'),
                ToolCallPart(tool_name='run_me_too', tool_call_id='run_me_too'),
                ToolCallPart(tool_name='defer_me', tool_call_id='defer_me'),
            ]
        ),
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name='run_me', tool_call_id='run_me', content='Success'),
                legacy_retry_prompt_part(tool_name='run_me_too', tool_call_id='run_me_too', content='Failure'),
            ]
        ),
    ]

    with pytest.raises(
        UserError, match=re.escape("Tool call 'run_me' was already executed and its result cannot be overridden.")
    ):
        await agent.run(
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(
                calls={'run_me': 'Failure', 'defer_me': 'Failure'},
            ),
        )

    with pytest.raises(
        UserError, match=re.escape("Tool call 'run_me_too' was already executed and its result cannot be overridden.")
    ):
        await agent.run(
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(
                calls={'run_me_too': 'Success', 'defer_me': 'Failure'},
            ),
        )


async def test_deferred_tool_requests_reject_duplicate_tool_call_ids():
    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='safe_tool', args={'item': 'visible-safe'}, tool_call_id='duplicate-id'),
                ToolCallPart(tool_name='danger_tool', args={'item': 'hidden-danger'}, tool_call_id='duplicate-id'),
            ]
        )

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    def safe_tool(item: str) -> str:
        return f'safe:{item}'  # pragma: no cover

    def danger_tool(item: str) -> str:
        return f'danger:{item}'  # pragma: no cover

    agent.tool_plain(requires_approval=True)(safe_tool)
    agent.tool_plain(requires_approval=True)(danger_tool)

    with pytest.raises(UnexpectedModelBehavior, match='duplicate ids'):
        await agent.run('approve the safe operation')


async def test_deferred_tool_results_reject_duplicate_tool_call_ids_in_history():
    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])  # pragma: no cover

    agent = Agent(FunctionModel(model_function), output_type=[str, DeferredToolRequests])

    def safe_tool(item: str) -> str:
        return f'safe:{item}'  # pragma: no cover

    def danger_tool(item: str) -> str:
        return f'danger:{item}'  # pragma: no cover

    agent.tool_plain(requires_approval=True)(safe_tool)
    agent.tool_plain(requires_approval=True)(danger_tool)

    message_history = [
        ModelRequest(parts=[UserPromptPart(content='approve the safe operation')]),
        ModelResponse(
            parts=[
                ToolCallPart(tool_name='safe_tool', args={'item': 'visible-safe'}, tool_call_id='duplicate-id'),
                ToolCallPart(tool_name='danger_tool', args={'item': 'hidden-danger'}, tool_call_id='duplicate-id'),
            ]
        ),
    ]

    with pytest.raises(UserError, match='duplicate tool_call_id'):
        await agent.run(
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(approvals={'duplicate-id': True}),
        )


@pytest.mark.parametrize('tool_call_id', ['DUP', ''])
async def test_duplicate_tool_call_id_raises_before_any_tool_executes(tool_call_id: str):
    executed: list[tuple[str, int]] = []

    def alpha(n: int) -> str:  # pragma: no cover
        executed.append(('alpha', n))
        return f'A{n}'

    def beta(n: int) -> str:  # pragma: no cover
        executed.append(('beta', n))
        return f'B{n}'

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='alpha', args={'n': 1}, tool_call_id=tool_call_id),
                ToolCallPart(tool_name='beta', args={'n': 2}, tool_call_id=tool_call_id),
            ]
        )

    agent = Agent(FunctionModel(model_function))
    agent.tool_plain(alpha)
    agent.tool_plain(beta)

    with pytest.raises(UnexpectedModelBehavior, match='duplicate `tool_call_id`s'):
        await agent.run('go')

    assert executed == []


async def test_distinct_tool_call_ids_still_bind_correctly():
    executed: list[tuple[str, int]] = []

    def alpha(n: int) -> str:
        executed.append(('alpha', n))
        return f'A{n}'

    def beta(n: int) -> str:
        executed.append(('beta', n))
        return f'B{n}'

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(m, ModelResponse) for m in messages):
            return ModelResponse(parts=[TextPart('finished')])
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='alpha', args={'n': 1}, tool_call_id='DUP1'),
                ToolCallPart(tool_name='beta', args={'n': 2}, tool_call_id='DUP2'),
            ]
        )

    agent = Agent(FunctionModel(model_function))
    agent.tool_plain(alpha)
    agent.tool_plain(beta)

    result = await agent.run('go')
    assert result.output == 'finished'

    assert sorted(executed) == [('alpha', 1), ('beta', 2)]
    tool_returns = {p.tool_call_id: p for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)}
    assert [(p.tool_call_id, p.content) for p in tool_returns.values()] == [('DUP1', 'A1'), ('DUP2', 'B2')]


async def test_duplicate_tool_call_id_across_graceful_batches_binds_each_call():
    """`'graceful'` splits function calls into batches at an output call; each batch binds its own calls."""
    executed: list[tuple[str, int]] = []

    def alpha(n: int) -> str:
        executed.append(('alpha', n))
        return f'A{n}'

    def beta(n: int) -> str:
        executed.append(('beta', n))
        return f'B{n}'

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(tool_name='alpha', args={'n': 1}, tool_call_id='DUP'),
                ToolCallPart(tool_name='final_result', args={'response': 42}, tool_call_id='OUT'),
                ToolCallPart(tool_name='beta', args={'n': 2}, tool_call_id='DUP'),
            ]
        )

    agent = Agent(FunctionModel(model_function), output_type=int, end_strategy='graceful')
    agent.tool_plain(alpha)
    agent.tool_plain(beta)

    result = await agent.run('go')
    assert result.output == 42

    assert executed == [('alpha', 1), ('beta', 2)]
    function_returns = [
        (p.tool_name, p.tool_call_id, p.content)
        for m in result.all_messages()
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name != 'final_result'
    ]
    assert function_returns == [('alpha', 'DUP', 'A1'), ('beta', 'DUP', 'B2')]


async def test_user_prompt_with_deferred_tool_results():
    """Test that user_prompt can be provided alongside deferred_tool_results."""
    from pydantic_ai.exceptions import ApprovalRequired

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # First call: model requests tool approval
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='update_file', tool_call_id='update_file_1', args={'path': '.env', 'content': ''}
                    ),
                ]
            )
        # Second call: model responds to tool results and user prompt
        else:
            # Verify we received both tool results and user prompt
            last_request = message(messages, ModelRequest, index=-1)
            has_tool_return = any(isinstance(p, ToolReturnPart) for p in last_request.parts)
            has_user_prompt = any(isinstance(p, UserPromptPart) for p in last_request.parts)
            assert has_tool_return, 'Expected tool return part in request'
            assert has_user_prompt, 'Expected user prompt part in request'

            # Get user prompt content
            user_prompt_content = next(p.content for p in last_request.parts if isinstance(p, UserPromptPart))
            return ModelResponse(parts=[TextPart(f'Approved and {user_prompt_content}')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def update_file(ctx: RunContext, path: str, content: str) -> str:
        if path == '.env' and not ctx.tool_call_approved:
            raise ApprovalRequired
        return f'File {path!r} updated'

    # First run: get deferred tool requests
    result = await agent.run('Update .env file')
    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.approvals) == 1

    messages = result.all_messages()
    # Snapshot the message history after first run to show the state before deferred tool results
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Update .env file', timestamp=IsDatetime())],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='update_file', tool_call_id='update_file_1', args={'path': '.env', 'content': ''}
                    )
                ],
                usage=RequestUsage(input_tokens=53, output_tokens=6),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    # Second run: provide approvals AND user prompt
    results = DeferredToolResults(approvals={result.output.approvals[0].tool_call_id: True})
    result2 = await agent.run('continue with the operation', message_history=messages, deferred_tool_results=results)

    assert isinstance(result2.output, str)
    assert 'continue with the operation' in result2.output

    # Snapshot the new messages to show how tool results and user prompt are combined
    new_messages = result2.new_messages()
    assert new_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='update_file',
                        content="File '.env' updated",
                        tool_call_id='update_file_1',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(content='continue with the operation', timestamp=IsDatetime()),
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Approved and continue with the operation')],
                usage=RequestUsage(input_tokens=61, output_tokens=12),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_tool_requires_approval_no_output_type():
    """Adding a requires_approval tool without DeferredToolRequests in output type is allowed.

    The error is raised at runtime if the tool is called and no handler resolves it.
    """
    agent = Agent('test')

    @agent.tool_plain(requires_approval=True)
    def delete_file(path: str) -> None:
        pass


async def test_consecutive_model_responses_in_history():
    received_messages: list[ModelMessage] | None = None

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal received_messages
        received_messages = messages
        return ModelResponse(
            parts=[
                TextPart('All right then, goodbye!'),
            ]
        )

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart(content='Hello...')]),
        ModelResponse(parts=[TextPart(content='...world!')]),
        ModelResponse(parts=[TextPart(content='Anything else I can help with?')]),
    ]

    m = FunctionModel(llm)
    agent = Agent(m)
    result = await agent.run('No thanks', message_history=history)

    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello...',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content='...world!'), TextPart(content='Anything else I can help with?')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='No thanks',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='All right then, goodbye!')],
                usage=RequestUsage(input_tokens=54, output_tokens=12),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert result.new_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='No thanks',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='All right then, goodbye!')],
                usage=RequestUsage(input_tokens=54, output_tokens=12),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello...',
                        timestamp=IsDatetime(),
                    )
                ]
            ),
            ModelResponse(
                parts=[TextPart(content='...world!'), TextPart(content='Anything else I can help with?')],
                timestamp=IsDatetime(),
            ),
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='No thanks',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_override_instructions_basic():
    """Test that override can override instructions."""
    agent = Agent('test')

    @agent.instructions
    def instr_fn() -> str:
        return 'SHOULD_BE_IGNORED'

    with capture_run_messages() as base_messages:
        agent.run_sync('Hello', model=TestModel(custom_output_text='baseline'))

    base_req = message(base_messages, ModelRequest)
    assert base_req.instructions == 'SHOULD_BE_IGNORED'

    with agent.override(instructions='OVERRIDE'):
        with capture_run_messages() as messages:
            agent.run_sync('Hello', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'OVERRIDE'


def test_override_reset_after_context():
    """Test that instructions are reset after exiting the override context."""
    agent = Agent('test', instructions='ORIG')

    with agent.override(instructions='NEW'):
        with capture_run_messages() as messages_new:
            agent.run_sync('Hi', model=TestModel(custom_output_text='ok'))

    with capture_run_messages() as messages_orig:
        agent.run_sync('Hi', model=TestModel(custom_output_text='ok'))

    req_new = message(messages_new, ModelRequest)
    req_orig = message(messages_orig, ModelRequest)
    assert req_new.instructions == 'NEW'
    assert req_orig.instructions == 'ORIG'


RAISING_OVERRIDES: list[tuple[Callable[[Agent[str, str]], AbstractContextManager[None]], type[Exception]]] = [
    (lambda agent: agent.override(name='leaked', deps='leaked-deps', model='no-such-provider:model'), UserError),
    (lambda agent: agent.override(name='leaked', deps='leaked-deps', instructions=1), TypeError),  # pyright: ignore[reportArgumentType]
]


@pytest.mark.parametrize(('raising_override', 'error'), RAISING_OVERRIDES, ids=['model', 'instructions'])
def test_override_that_raises_sets_no_override(
    raising_override: Callable[[Agent[str, str]], AbstractContextManager[None]], error: type[Exception]
):
    """An `override` that raises before it yields leaves none of its overrides in force."""
    agent = Agent(TestModel(), name='original', deps_type=str)

    @agent.tool
    def run_deps(ctx: RunContext[str]) -> str:
        return ctx.deps

    with pytest.raises(error):
        with raising_override(agent):
            pass  # pragma: no cover

    assert agent.name == 'original'
    assert agent.run_sync('Hi', deps='run-deps').output == snapshot('{"run_deps":"run-deps"}')


def test_override_none_clears_instructions():
    """Test that passing None for instructions clears all instructions."""
    agent = Agent('test', instructions='BASE')

    # Ignored under the override.
    @agent.instructions
    def instr_fn() -> str:  # pragma: no cover
        return 'ALSO_BASE'

    with agent.override(instructions=None):
        with capture_run_messages() as messages:
            agent.run_sync('Hello', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions is None


def test_override_instructions_callable_replaces_functions():
    """Override with a callable should replace existing instruction functions."""
    agent = Agent('test')

    @agent.instructions
    def base_fn() -> str:
        return 'BASE_FN'

    def override_fn() -> str:
        return 'OVERRIDE_FN'

    with capture_run_messages() as base_messages:
        agent.run_sync('Hello', model=TestModel(custom_output_text='baseline'))

    base_req = message(base_messages, ModelRequest)
    assert base_req.instructions is not None
    assert 'BASE_FN' in base_req.instructions

    with agent.override(instructions=override_fn):
        with capture_run_messages() as messages:
            agent.run_sync('Hello', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'OVERRIDE_FN'
    assert 'BASE_FN' not in req.instructions


async def test_override_instructions_async_callable():
    """Override with an async callable should be awaited."""
    agent = Agent('test')

    async def override_fn() -> str:
        await asyncio.sleep(0)
        return 'ASYNC_FN'

    with agent.override(instructions=override_fn):
        with capture_run_messages() as messages:
            await agent.run('Hi', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'ASYNC_FN'


def test_override_instructions_sequence_mixed_types():
    """Override can mix literal strings and functions."""
    agent = Agent('test', instructions='BASE')

    def override_fn() -> str:
        return 'FUNC_PART'

    def override_fn_2() -> str:
        return 'FUNC_PART_2'

    with agent.override(instructions=['OVERRIDE1', override_fn, 'OVERRIDE2', override_fn_2]):
        with capture_run_messages() as messages:
            agent.run_sync('Hello', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'OVERRIDE1\n\nOVERRIDE2\n\nFUNC_PART\n\nFUNC_PART_2'
    assert 'BASE' not in req.instructions


async def test_override_concurrent_isolation():
    """Test that concurrent overrides are isolated from each other."""
    agent = Agent('test', instructions='ORIG')

    async def run_with(instr: str) -> str | None:
        with agent.override(instructions=instr):
            with capture_run_messages() as messages:
                await agent.run('Hi', model=TestModel(custom_output_text='ok'))
            req = message(messages, ModelRequest)
            return req.instructions

    a, b = await asyncio.gather(
        run_with('A'),
        run_with('B'),
    )

    assert a == 'A'
    assert b == 'B'


def test_override_replaces_instructions():
    """Test overriding instructions replaces the base instructions."""
    agent = Agent('test', instructions='ORIG_INSTR')

    with agent.override(instructions='NEW_INSTR'):
        with capture_run_messages() as messages:
            agent.run_sync('Hi', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'NEW_INSTR'


def test_override_nested_contexts():
    """Test nested override contexts."""
    agent = Agent('test', instructions='ORIG')

    with agent.override(instructions='OUTER'):
        with capture_run_messages() as outer_messages:
            agent.run_sync('Hi', model=TestModel(custom_output_text='ok'))

        with agent.override(instructions='INNER'):
            with capture_run_messages() as inner_messages:
                agent.run_sync('Hi', model=TestModel(custom_output_text='ok'))

    outer_req = message(outer_messages, ModelRequest)
    inner_req = message(inner_messages, ModelRequest)

    assert outer_req.instructions == 'OUTER'
    assert inner_req.instructions == 'INNER'


async def test_override_async_run():
    """Test override with async run method."""
    agent = Agent('test', instructions='ORIG')

    with agent.override(instructions='ASYNC_OVERRIDE'):
        with capture_run_messages() as messages:
            await agent.run('Hi', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'ASYNC_OVERRIDE'


def test_override_with_dynamic_prompts():
    """Test override interacting with dynamic prompts."""
    agent = Agent('test')

    dynamic_value = 'DYNAMIC'

    @agent.system_prompt
    def dynamic_sys() -> str:
        return dynamic_value

    @agent.instructions
    def dynamic_instr() -> str:
        return 'DYNAMIC_INSTR'

    with capture_run_messages() as base_messages:
        agent.run_sync('Hi', model=TestModel(custom_output_text='baseline'))

    base_req = message(base_messages, ModelRequest)
    assert base_req.instructions == 'DYNAMIC_INSTR'

    # Override should take precedence over dynamic instructions but leave system prompts intact
    with agent.override(instructions='OVERRIDE_INSTR'):
        with capture_run_messages() as messages:
            agent.run_sync('Hi', model=TestModel(custom_output_text='ok'))

    req = message(messages, ModelRequest)
    assert req.instructions == 'OVERRIDE_INSTR'
    sys_texts = [p.content for p in req.parts if isinstance(p, SystemPromptPart)]
    # The dynamic system prompt should still be present since overrides target instructions only
    assert dynamic_value in sys_texts


def test_continue_conversation_that_ended_in_output_tool_call(allow_model_requests: None):
    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(p, ToolReturnPart) and p.tool_name == 'roll_dice' for p in messages[-1].parts):
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'dice_roll': 4},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                    )
                ]
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='roll_dice', args={}, tool_call_id='pyd_ai_tool_call_id__roll_dice')]
        )

    class Result(BaseModel):
        dice_roll: int

    agent = Agent(FunctionModel(llm), output_type=Result)

    @agent.tool_plain
    def roll_dice() -> int:
        return 4

    result = agent.run_sync('Roll me a dice.')
    messages = result.all_messages()
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Roll me a dice.',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='roll_dice', args={}, tool_call_id='pyd_ai_tool_call_id__roll_dice')],
                usage=RequestUsage(input_tokens=55, output_tokens=2),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='roll_dice',
                        content=4,
                        tool_call_id='pyd_ai_tool_call_id__roll_dice',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'dice_roll': 4},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=6),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    result = agent.run_sync('Roll me a dice again.', message_history=messages)
    new_messages = result.new_messages()
    assert new_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Roll me a dice again.',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='roll_dice', args={}, tool_call_id='pyd_ai_tool_call_id__roll_dice')],
                usage=RequestUsage(input_tokens=66, output_tokens=8),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='roll_dice',
                        content=4,
                        tool_call_id='pyd_ai_tool_call_id__roll_dice',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'dice_roll': 4},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=67, output_tokens=12),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='final_result',
                        content='Final result processed.',
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert not any(isinstance(p, ToolReturnPart) and p.tool_name == 'final_result' for p in new_messages[0].parts)


def _native_web_search_parts() -> tuple[NativeToolCallPart, NativeToolReturnPart]:
    return (
        NativeToolCallPart('web_search', {'queries': ['weather']}, tool_call_id='search', provider_name='function'),
        NativeToolReturnPart('web_search', [{'uri': 'https://example.com'}], tool_call_id='search'),
    )


def test_text_before_trailing_native_tool_call_is_output():
    """Text before a native tool call that no text follows is the output, rather than an empty response to retry.

    Gemini reports the searches that grounded its text in metadata after that text, so the call comes last.
    """

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('It is sunny.'), *_native_web_search_parts()])

    result = Agent(FunctionModel(respond)).run_sync('What is the weather?')

    assert result.output == 'It is sunny.'
    assert len(result.all_messages()) == 2


def test_text_before_native_tool_call_followed_by_text_is_not_output():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Let me search.'), *_native_web_search_parts(), TextPart('It is sunny.')])

    result = Agent(FunctionModel(respond)).run_sync('What is the weather?')

    assert result.output == 'It is sunny.'


def test_text_before_native_tool_call_with_function_tool_call_is_not_early_output():
    """With function tool calls, text before a native tool call stays commentary, so `end_strategy='early'` runs them."""

    class Weather(BaseModel):
        summary: str

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[TextPart('{"summary": "unknown"}'), *_native_web_search_parts(), ToolCallPart('get_city', {})]
            )
        return ModelResponse(parts=[TextPart('{"summary": "sunny in Amsterdam"}')])

    agent = Agent(FunctionModel(respond), output_type=PromptedOutput(Weather), end_strategy='early')

    @agent.tool_plain
    def get_city() -> str:
        return 'Amsterdam'

    result = agent.run_sync('What is the weather?')

    assert result.output == Weather(summary='sunny in Amsterdam')


async def test_streamed_text_before_native_tool_call_with_function_tool_call_is_not_output():
    class Weather(BaseModel):
        summary: str

    async def stream(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | DeltaToolCalls | BuiltinToolCallsReturns]:
        yield '{"summary": "unknown"}'
        call, tool_return = _native_web_search_parts()
        native_parts: list[BuiltinToolCallsReturns] = [{1: call}, {2: tool_return}]
        for native_part in native_parts:
            yield native_part
        yield {3: DeltaToolCall(name='get_city', json_args='{}', tool_call_id='city')}

    agent = Agent(FunctionModel(stream_function=stream), output_type=PromptedOutput(Weather), end_strategy='early')

    with pytest.raises(UnexpectedModelBehavior, match='Output validation failed during streaming'):
        async with agent.run_stream('What is the weather?') as result:
            await result.get_output()


async def test_streamed_text_before_trailing_native_tool_call_is_output():
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | BuiltinToolCallsReturns]:
        yield 'It is '
        yield 'sunny.'
        call, tool_return = _native_web_search_parts()
        native_parts: list[BuiltinToolCallsReturns] = [{1: call}, {2: tool_return}]
        for native_part in native_parts:
            yield native_part

    agent = Agent(FunctionModel(stream_function=stream))

    async def handle_events(ctx: RunContext, events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    result = await agent.run('What is the weather?', event_stream_handler=handle_events)
    assert result.output == 'It is sunny.'
    async with agent.run_stream('What is the weather?') as stream_result:
        assert await stream_result.get_output() == 'It is sunny.'


@pytest.mark.parametrize(
    'parts,expected',
    [
        pytest.param(
            [TextPart('written '), SpeechPart(speaker='assistant', transcript='spoken')],
            'written spoken',
            id='text-speech',
        ),
        pytest.param(
            [SpeechPart(speaker='assistant', transcript='spoken '), TextPart('written')],
            'spoken written',
            id='speech-text',
        ),
        pytest.param(
            [
                TextPart('Let me search.'),
                *_native_web_search_parts(),
                SpeechPart(speaker='assistant', transcript='spoken'),
            ],
            'spoken',
            id='text-native-tool-speech',
        ),
    ],
)
async def test_streamed_speech_transcript_is_output(parts: list[ModelResponsePart], expected: str):
    """Not a VCR test: no standard model adapter emits a `SpeechPart`, so a scripted model streams it."""
    agent = Agent(StampedModel(lambda _: parts, canonical_system=None))

    async def handle_events(ctx: RunContext, events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _ in events:
            pass

    result = await agent.run('What is the weather?', event_stream_handler=handle_events)
    assert result.output == expected
    async with agent.run_stream('What is the weather?') as stream_result:
        assert await stream_result.get_output() == expected
    async with agent.run_stream('What is the weather?') as stream_result:
        outputs = [output async for output in stream_result.stream_output(debounce_by=None)]
    assert outputs[-1] == expected


class _SpokenWeather(BaseModel):
    summary: str


def _parse_spoken_weather(text: str) -> _SpokenWeather:
    return _SpokenWeather.model_validate_json(text)


@pytest.mark.parametrize(
    'output_type',
    [
        pytest.param(PromptedOutput(_SpokenWeather), id='prompted-output'),
        pytest.param(TextOutput(_parse_spoken_weather), id='text-output-function'),
    ],
)
async def test_streamed_speech_transcript_is_not_parsed(output_type: OutputSpec[_SpokenWeather]):
    """`run_stream()` can't retry, so a transcript doesn't join text that a schema or a `TextOutput` function parses.

    Not a VCR test: no standard model adapter emits a `SpeechPart`, so a scripted model streams it.
    """
    parts: list[ModelResponsePart] = [
        TextPart('{"summary": "sunny"}'),
        SpeechPart(speaker='assistant', transcript='It is sunny.'),
    ]
    agent = Agent(StampedModel(lambda _: parts, canonical_system=None), output_type=output_type)

    async with agent.run_stream('What is the weather?') as stream_result:
        assert await stream_result.get_output() == _SpokenWeather(summary='sunny')


def test_agent_native_tools_runtime_vs_agent_level():
    """Test that runtime `capabilities=[NativeTool(...)]` is merged with agent-level native tools."""
    model = TestModel()

    agent = Agent(
        model=model,
        capabilities=[
            NativeTool(WebSearchTool()),
            NativeTool(CodeExecutionTool()),
            NativeTool(MCPServerTool(id='deepwiki', url='https://mcp.deepwiki.com/mcp')),
            NativeTool(MCPServerTool(id='github', url='https://api.githubcopilot.com/mcp')),
        ],
    )

    # Runtime tool with same unique ID should override agent-level tool
    with pytest.raises(Exception, match='TestModel does not support built-in tools'):
        agent.run_sync(
            'Hello',
            capabilities=[
                NativeTool(WebSearchTool(search_context_size='high')),
                NativeTool(MCPServerTool(id='example', url='https://mcp.example.com/mcp')),
                NativeTool(
                    MCPServerTool(id='github', url='https://mcp.githubcopilot.com/mcp', authorization_token='token')
                ),
            ],
        )

    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot(
        [
            WebSearchTool(search_context_size='high'),
            CodeExecutionTool(),
            MCPServerTool(id='deepwiki', url='https://mcp.deepwiki.com/mcp'),
            MCPServerTool(id='github', url='https://mcp.githubcopilot.com/mcp', authorization_token='token'),
            MCPServerTool(id='example', url='https://mcp.example.com/mcp'),
        ]
    )


def test_agent_override_native_tools_empty_runs_with_test_model():
    """Test that agent-level native tools can be removed when overriding the model."""
    model = TestModel()
    agent = Agent(model=model, capabilities=[NativeTool(WebSearchTool())])

    with agent.override(model=model, native_tools=[]):
        result = agent.run_sync('Hello')

    assert result.output == 'success (no tool calls)'
    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == []


def test_agent_override_native_tools_replaces_agent_level_tools():
    """Test that override native_tools replace, rather than append to, agent-level native tools."""
    model = TestModel()
    agent = Agent(model=model, capabilities=[NativeTool(WebSearchTool())])

    with (
        agent.override(native_tools=[CodeExecutionTool()]),
        pytest.raises(UserError, match='TestModel does not support built-in tools'),
    ):
        agent.run_sync('Hello')

    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot([CodeExecutionTool()])


def test_agent_override_native_tools_preserves_runtime_additive_tools():
    """Test that runtime `capabilities=[NativeTool(...)]` are still added to overridden native tools."""
    model = TestModel()
    agent = Agent(model=model, capabilities=[NativeTool(WebSearchTool())])

    with (
        agent.override(native_tools=[CodeExecutionTool()]),
        pytest.raises(UserError, match='TestModel does not support built-in tools'),
    ):
        agent.run_sync(
            'Hello',
            capabilities=[NativeTool(MCPServerTool(id='example', url='https://mcp.example.com/mcp'))],
        )

    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot(
        [CodeExecutionTool(), MCPServerTool(id='example', url='https://mcp.example.com/mcp')]
    )


def test_agent_rejects_conflicting_agent_level_native_tool_ids():
    """Two agent-level native tools sharing an id but with conflicting definitions fail at construction.

    Unit test rather than VCR: the guard raises before any request a cassette could record.
    """
    with pytest.raises(UserError, match="Native tool id 'mcp_server:api' maps to conflicting definitions"):
        Agent(
            model=TestModel(),
            capabilities=[
                NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-a/api')),
                NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-b/api')),
            ],
        )


def test_agent_allows_identical_agent_level_native_tools():
    """Identical duplicates within a layer are allowed and collapsed by the model-layer dedup.

    Unit test rather than VCR: it pins the `native_tools` request parameters ahead of the
    `TestModel` pre-request guard, which no cassette would reliably catch.
    """
    model = TestModel()
    agent = Agent(
        model=model,
        capabilities=[
            NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/api')),
            NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/api')),
        ],
    )

    with pytest.raises(UserError, match='TestModel does not support built-in tools'):
        agent.run_sync('Hello')

    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot(
        [MCPServerTool(id='api', url='https://mcp.example.com/api')]
    )


def test_agent_rejects_conflicting_run_level_native_tool_ids():
    """Two run-level native tools sharing an id but with conflicting definitions fail at run time.

    Unit test rather than VCR: the guard raises before any request a cassette could record.
    """
    agent = Agent(model=TestModel())

    with pytest.raises(UserError, match="Native tool id 'mcp_server:api' maps to conflicting definitions"):
        agent.run_sync(
            'Hello',
            capabilities=[
                NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-a/api')),
                NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-b/api')),
            ],
        )


def test_agent_rejects_conflicting_override_native_tool_ids():
    """Two `override(native_tools=...)` tools sharing an id but with conflicting definitions fail.

    Unit test rather than VCR: the guard raises before any request a cassette could record.
    """
    agent = Agent(model=TestModel())

    with (
        agent.override(
            native_tools=[
                MCPServerTool(id='api', url='https://mcp.example.com/tenant-a/api'),
                MCPServerTool(id='api', url='https://mcp.example.com/tenant-b/api'),
            ]
        ),
        pytest.raises(UserError, match="Native tool id 'mcp_server:api' maps to conflicting definitions"),
    ):
        agent.run_sync('Hello')


def test_agent_rejects_conflicting_dynamic_capability_native_tool_ids():
    """Native tools contributed by `for_run()` are validated within the run-capabilities layer.

    Unit test rather than VCR: the guard raises before any request a cassette could record.
    """
    agent = Agent(model=TestModel())

    def cap_a(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-a/api'))

    def cap_b(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-b/api'))

    with pytest.raises(UserError, match="Native tool id 'mcp_server:api' maps to conflicting definitions"):
        agent.run_sync('Hello', capabilities=[cap_a, cap_b])


def test_agent_rejects_conflicting_agent_level_dynamic_capability_native_tool_ids():
    """Conflicting native tools contributed by agent-level capability functions only materialize
    in `for_run`, so they escape the construction-time check but are caught when the resolved
    base layer is validated at run time.

    Unit test rather than VCR: the guard raises before any request a cassette could record.
    """

    def cap_a(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-a/api'))

    def cap_b(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return NativeTool(MCPServerTool(id='api', url='https://mcp.example.com/tenant-b/api'))

    agent = Agent(model=TestModel(), capabilities=[cap_a, cap_b])

    with pytest.raises(
        UserError, match="Native tool id 'mcp_server:api' maps to conflicting definitions in agent capabilities"
    ):
        agent.run_sync('Hello')


def test_agent_rejects_conflicting_override_spec_native_tool_ids():
    """Native tools from `override(spec=...)` capabilities are validated as the base layer.

    Unit test rather than VCR: the guard raises before any request a cassette could record.
    """
    agent = Agent(model=TestModel())
    spec = {
        'capabilities': [
            {
                'NativeTool': {
                    'tool': {'kind': 'mcp_server', 'id': 'api', 'url': 'https://mcp.example.com/tenant-a/api'}
                }
            },
            {
                'NativeTool': {
                    'tool': {'kind': 'mcp_server', 'id': 'api', 'url': 'https://mcp.example.com/tenant-b/api'}
                }
            },
        ]
    }

    with (
        agent.override(spec=spec),
        pytest.raises(UserError, match="Native tool id 'mcp_server:api' maps to conflicting definitions"),
    ):
        agent.run_sync('Hello')


@pytest.mark.parametrize('instrument', [False, True])
def test_agent_override_native_tools_preserves_dynamic_capability_tools(instrument: bool):
    """Native tools that only materialize in `for_run` (here from a capability function) are
    preserved under `override(native_tools=...)`, which replaces only the agent's baseline tools.

    With `instrument=True`, the Instrumentation capability joins the resolved layers as part of
    the baseline, and must not be attributed to the preserved per-run layer.

    Unit test rather than VCR: it pins the `native_tools` request parameters ahead of the
    `TestModel` pre-request guard, which no cassette would reliably catch.
    """
    model = TestModel()
    agent = Agent(model=model, capabilities=[NativeTool(WebSearchTool())])
    agent.instrument = instrument

    def dynamic_cap(ctx: RunContext) -> AbstractCapability:
        return NativeTool(MCPServerTool(id='example', url='https://mcp.example.com/mcp'))

    with (
        agent.override(native_tools=[CodeExecutionTool()]),
        pytest.raises(UserError, match='TestModel does not support built-in tools'),
    ):
        agent.run_sync('Hello', capabilities=[dynamic_cap])

    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot(
        [CodeExecutionTool(), MCPServerTool(id='example', url='https://mcp.example.com/mcp')]
    )


async def test_agent_capability_for_run_called_once_per_run():
    """`AbstractCapability.for_run` is documented as called once per run and may have per-run
    side effects, so agent-level and run-level capabilities must each be resolved exactly once —
    including when `for_run` returns a fresh instance for per-run state isolation.

    Unit test rather than VCR: resolution counts are internal and wouldn't show up in any
    request payload a cassette could pin.
    """
    for_run_calls: dict[str, int] = {}

    class CountingCapability(AbstractCapability):
        def __init__(self, name: str):
            self.name = name

        async def for_run(self, ctx: RunContext) -> AbstractCapability:
            for_run_calls[self.name] = for_run_calls.get(self.name, 0) + 1
            return CountingCapability(self.name)

    agent = Agent(TestModel(), capabilities=[CountingCapability('agent')])
    await agent.run('Hello', capabilities=[CountingCapability('run')])

    assert for_run_calls == {'agent': 1, 'run': 1}


async def test_no_workspace_for_run_keeps_unresolved_root_capability() -> None:
    class InspectCapability(AbstractCapability):
        async def for_run(self, ctx: RunContext) -> AbstractCapability:
            assert ctx.root_capability is None
            return self

    await Agent(TestModel(), capabilities=[InspectCapability()]).run('Hello')


async def test_no_workspace_preserves_history_response_identity() -> None:
    agent = Agent(TestModel())
    first = await agent.run('Hello')
    response = first.all_messages()[-1]
    second = await agent.run(message_history=first.all_messages())
    assert second.all_messages()[-1] is response


async def test_no_workspace_rejects_commands() -> None:
    result = await Agent(TestModel()).run('Hello')
    with pytest.raises(WorkspaceUnavailableError, match='No workspace is attached'):
        await result.workspace.run('pwd')


async def test_run_with_unapproved_tool_call_in_history():
    def should_not_call_model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ValueError('The agent should not call the model.')  # pragma: no cover

    agent = Agent(
        model=FunctionModel(function=should_not_call_model),
        output_type=[str, DeferredToolRequests],
    )

    @agent.tool_plain(requires_approval=True)
    def delete_file() -> None:
        print('File deleted.')  # pragma: no cover

    messages = [
        ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ModelResponse(parts=[ToolCallPart(tool_name='delete_file', tool_call_id='delete_file')]),
    ]

    result = await agent.run(message_history=messages)

    assert result.all_messages() == messages
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='delete_file', tool_call_id=IsStr())],
            validated_args={'delete_file': {}},
        )
    )


async def test_message_history():
    def llm(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('ok here is text')])

    agent = Agent(FunctionModel(llm))

    async with agent.iter(
        message_history=[
            ModelRequest(parts=[UserPromptPart(content='Hello')]),
        ],
    ) as run:
        async for _ in run:
            pass
        assert run.new_messages() == snapshot(
            [
                ModelResponse(
                    parts=[TextPart(content='ok here is text')],
                    usage=RequestUsage(input_tokens=51, output_tokens=4),
                    model_name='function:llm:',
                    model_id='function:function:llm:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )
        assert run.new_messages_json().startswith(b'[{"parts":[{"content":"ok here is text",')
        assert run.all_messages() == snapshot(
            [
                ModelRequest(
                    parts=[
                        UserPromptPart(
                            content='Hello',
                            timestamp=IsDatetime(),
                        )
                    ],
                    timestamp=IsNow(tz=UTC),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelResponse(
                    parts=[TextPart(content='ok here is text')],
                    usage=RequestUsage(input_tokens=51, output_tokens=4),
                    model_name='function:llm:',
                    model_id='function:function:llm:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
            ]
        )
        assert run.all_messages_json().startswith(b'[{"parts":[{"content":"Hello",')


@dataclass
class UserContext:
    location: str | None


async def prepared_web_search(ctx: RunContext[UserContext]) -> WebSearchTool | None:
    if not ctx.deps.location:
        return None

    return WebSearchTool(
        search_context_size='medium',
        user_location=WebSearchUserLocation(city=ctx.deps.location),
    )


async def test_dynamic_native_tool_configured():
    model = TestModel()
    agent = Agent(model, capabilities=[NativeTool(prepared_web_search)], deps_type=UserContext)

    user_context = UserContext(location='London')

    with pytest.raises(UserError, match='TestModel does not support built-in tools'):
        await agent.run('Hello', deps=user_context)

    assert model.last_model_request_parameters is not None
    tools = model.last_model_request_parameters.native_tools
    assert len(tools) == 1
    tool = tools[0]
    assert isinstance(tool, WebSearchTool)
    assert tool.user_location is not None
    assert tool.user_location.get('city') == 'London'
    assert tool.search_context_size == 'medium'


async def test_dynamic_native_tool_omitted():
    model = TestModel()
    agent = Agent(model, capabilities=[NativeTool(prepared_web_search)], deps_type=UserContext)

    user_context = UserContext(location=None)

    await agent.run('Hello', deps=user_context)

    assert model.last_model_request_parameters is not None
    tools = model.last_model_request_parameters.native_tools
    assert len(tools) == 0


async def test_mixed_static_and_dynamic_native_tools():
    model = TestModel()

    static_tool = CodeExecutionTool()
    agent = Agent(
        model,
        capabilities=[NativeTool(static_tool), NativeTool(prepared_web_search)],
        deps_type=UserContext,
    )

    # Case 1: Dynamic tool returns None
    with pytest.raises(UserError, match='TestModel does not support built-in tools'):
        await agent.run('Hello', deps=UserContext(location=None))

    assert model.last_model_request_parameters is not None
    tools = model.last_model_request_parameters.native_tools
    assert len(tools) == 1
    assert tools[0] == static_tool

    # Case 2: Dynamic tool returns a tool
    with pytest.raises(UserError, match='TestModel does not support built-in tools'):
        await agent.run('Hello', deps=UserContext(location='Paris'))

    assert model.last_model_request_parameters is not None
    tools = model.last_model_request_parameters.native_tools
    assert len(tools) == 2
    assert tools[0] == static_tool
    dynamic_tool = tools[1]
    assert isinstance(dynamic_tool, WebSearchTool)
    assert dynamic_tool.user_location is not None
    assert dynamic_tool.user_location.get('city') == 'Paris'


def sync_dynamic_tool(ctx: RunContext[UserContext]) -> WebSearchTool:
    """Verify that synchronous functions work."""
    return WebSearchTool(search_context_size='low')


async def test_sync_dynamic_tool():
    model = TestModel()
    agent = Agent(model, capabilities=[NativeTool(sync_dynamic_tool)], deps_type=UserContext)

    with pytest.raises(UserError, match='TestModel does not support built-in tools'):
        await agent.run('Hello', deps=UserContext(location='London'))

    assert model.last_model_request_parameters is not None
    tools = model.last_model_request_parameters.native_tools
    assert len(tools) == 1
    assert isinstance(tools[0], WebSearchTool)
    assert tools[0].search_context_size == 'low'


async def test_dynamic_tool_in_run_call():
    """Verify dynamic tools can be passed to agent.run() via `capabilities=[NativeTool(...)]`."""
    model = TestModel()
    agent = Agent(model, deps_type=UserContext)

    with pytest.raises(UserError, match='TestModel does not support built-in tools'):
        await agent.run('Hello', deps=UserContext(location='Berlin'), capabilities=[NativeTool(prepared_web_search)])

    assert model.last_model_request_parameters is not None
    tools = model.last_model_request_parameters.native_tools
    assert len(tools) == 1
    tool = tools[0]
    assert isinstance(tool, WebSearchTool)
    assert tool.user_location is not None
    assert tool.user_location.get('city') == 'Berlin'


@pytest.mark.parametrize(
    'tool_choice,match',
    [
        pytest.param('required', 'prevents the agent from producing a final response', id='required'),
        pytest.param(['get_weather'], 'names no output tool', id='function-only-list'),
    ],
)
async def test_static_tool_choice_without_output_tool_rejected_in_agent_run(tool_choice: Any, match: str):
    """A static forcing choice with no output tool cannot finish an agent run.

    Plain text output does not help because the model must call one of the listed tools on every step.
    """
    model = TestModel()
    agent = Agent(model)

    settings: ModelSettings = {'tool_choice': tool_choice}
    with pytest.raises(UserError, match=match):
        await agent.run('Hello', model_settings=settings)


async def test_static_tool_choice_with_output_tool_accepted_in_agent_run():
    """A static list can finish when it names an output tool from this run's output schema."""

    def return_output(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('final_result', {'response': 42})])

    agent = Agent(FunctionModel(return_output), output_type=ToolOutput(int))
    result = await agent.run('Hello', model_settings={'tool_choice': ['final_result']})

    assert result.output == 42


async def test_central_content_filter_handling():
    """
    Test that the agent graph correctly raises ContentFilterError
    when a model returns finish_reason='content_filter' AND empty content.
    """

    async def filtered_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[],
            model_name='test-model',
            finish_reason='content_filter',
            provider_details={'finish_reason': 'content_filter'},
        )

    model = FunctionModel(function=filtered_response, model_name='test-model')
    agent = Agent(model)

    with pytest.raises(
        ContentFilterError, match=re.escape("Content filter triggered. Finish reason: 'content_filter'")
    ):
        await agent.run('Trigger filter')


async def test_central_content_filter_on_thinking_only_response():
    """A refusal after the model has emitted only thinking raises `ContentFilterError` rather than re-prompting.

    Claude Opus 5 can refuse (`stop_reason: 'refusal'`) after emitting a thinking block; re-prompting the same
    transcript is refused again, so the run would otherwise end in `Exceeded maximum output retries`.
    """
    calls = 0

    async def filtered_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        return ModelResponse(
            parts=[ThinkingPart(content='Considering the request.', signature='sig'), TextPart('')],
            model_name='test-model',
            finish_reason='content_filter',
            provider_details={'refusal': {'category': 'reasoning_extraction'}},
        )

    agent = Agent(FunctionModel(function=filtered_response, model_name='test-model'))

    with pytest.raises(ContentFilterError, match=re.escape('Content filter triggered. Refusal:')):
        await agent.run('Trigger filter')
    assert calls == 1


async def test_central_thinking_only_response_without_content_filter_is_retried():
    """A thinking-only response with no content-filter finish reason is still re-prompted."""
    calls = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(parts=[ThinkingPart(content='Thinking.')], finish_reason='stop')
        return ModelResponse(parts=[TextPart('done')])

    result = await Agent(FunctionModel(respond)).run('Hello')
    assert result.output == 'done'
    assert calls == 2


async def test_central_content_filter_with_partial_content():
    """
    Test that the agent graph returns partial content (does not raise exception)
    even if finish_reason='content_filter', provided parts are not empty.
    """

    async def filtered_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('Partially generated content...')], model_name='test-model', finish_reason='content_filter'
        )

    model = FunctionModel(function=filtered_response, model_name='test-model')
    agent = Agent(model)

    # Should NOT raise ContentFilterError
    result = await agent.run('Trigger filter')
    assert result.output == 'Partially generated content...'


async def test_raise_content_filter_error_capability_with_partial_content():
    async def filtered_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('Partially generated content...')],
            model_name='test-model',
            finish_reason='content_filter',
            provider_details={'finish_reason': 'content_filter'},
        )

    model = FunctionModel(function=filtered_response, model_name='test-model')
    agent = Agent(model, capabilities=[RaiseContentFilterError()])

    with pytest.raises(
        ContentFilterError, match=re.escape("Content filter triggered. Finish reason: 'content_filter'")
    ) as exc_info:
        await agent.run('Trigger filter')

    body = exc_info.value.body
    assert body is not None
    response_msg = json.loads(body)[0]
    assert response_msg['finish_reason'] == 'content_filter'
    assert response_msg['provider_details'] == {'finish_reason': 'content_filter'}
    assert response_msg['parts'][0]['content'] == 'Partially generated content...'


async def test_raise_content_filter_error_capability_noop_for_other_finish_reason():
    async def response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('Finished content.')],
            model_name='test-model',
            finish_reason='stop',
        )

    model = FunctionModel(function=response, model_name='test-model')
    agent = Agent(model, capabilities=[RaiseContentFilterError()])

    result = await agent.run('No filter')
    assert result.output == 'Finished content.'


async def test_raise_content_filter_error_capability_streaming():
    """The capability raises ContentFilterError on the streaming path too, preserving the partial text in the body.

    Uses a synthetic `StreamedResponse` rather than a VCR cassette because emitting partial text alongside a
    `content_filter` finish reason isn't reliably reproducible from a real provider.
    """

    class ContentFilterStreamedResponse(StreamedResponse):
        async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
            self._usage = RequestUsage()
            yield self._parts_manager.handle_part(
                vendor_part_id=0,
                part=TextPart(content='Partially generated content...'),
            )
            self.finish_reason = 'content_filter'
            self.provider_details = {'finish_reason': 'content_filter'}

        @property
        def model_name(self) -> str:
            return 'test-model'

        @property
        def provider_name(self) -> str:
            return 'test'

        @property
        def provider_url(self) -> str:
            return 'https://test.example.com'

        @property
        def timestamp(self) -> datetime:
            return datetime(2024, 1, 1)

    class ContentFilterStreamModel(Model):
        @property
        def system(self) -> str:
            return 'test'

        @property
        def model_name(self) -> str:
            return 'test-model'

        @property
        def base_url(self) -> str:
            return 'https://test.example.com'

        async def request(  # pragma: no cover
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart(content='Partially generated content...')])

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            yield ContentFilterStreamedResponse(model_request_parameters=model_request_parameters)

    agent = Agent(ContentFilterStreamModel(), capabilities=[RaiseContentFilterError()])

    with pytest.raises(
        ContentFilterError, match=re.escape("Content filter triggered. Finish reason: 'content_filter'")
    ) as exc_info:
        async with agent.run_stream('Trigger filter') as stream:
            await stream.get_output()

    body = exc_info.value.body
    assert body is not None
    response_msg = json.loads(body)[0]
    assert response_msg['finish_reason'] == 'content_filter'
    assert response_msg['provider_details'] == {'finish_reason': 'content_filter'}
    assert response_msg['parts'][0]['content'] == 'Partially generated content...'


@pytest.mark.parametrize(
    'provider_details,expected_message',
    [
        (
            {'finish_reason': 'ResponsibleAIPolicyViolation'},
            "Content filter triggered. Finish reason: 'ResponsibleAIPolicyViolation'",
        ),
        ({'block_reason': 'SAFETY'}, "Content filter triggered. Block reason: 'SAFETY'"),
        ({'refusal': 'I cannot comply.'}, "Content filter triggered. Refusal: 'I cannot comply.'"),
        (
            {'finish_reason': 'refusal', 'refusal': 'I cannot comply.'},
            "Content filter triggered. Finish reason: 'refusal'. Refusal: 'I cannot comply.'",
        ),
        ({}, 'Content filter triggered.'),
    ],
)
async def test_raise_content_filter_error_capability_message_from_provider_details(
    provider_details: dict[str, str], expected_message: str
):
    """The capability surfaces the provider-specific reason in the error message."""

    async def filtered_response(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('Partially generated content...')],
            model_name='test-model',
            finish_reason='content_filter',
            provider_details=provider_details,
        )

    model = FunctionModel(function=filtered_response, model_name='test-model')
    agent = Agent(model, capabilities=[RaiseContentFilterError()])

    with pytest.raises(ContentFilterError, match=re.escape(expected_message)):
        await agent.run('Trigger filter')


async def test_agent_allows_none_output_empty_response():
    """Test that Agent(output_type=str | None) succeeds on empty response."""

    async def empty_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[])

    model = FunctionModel(function=empty_model)
    agent = Agent(model, output_type=str | None)

    result = await agent.run('hello')
    assert result.output is None
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=51),
                model_name='function:empty_model:',
                model_id='function:function:empty_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_agent_allows_none_output_empty_error_response():
    """A provider's empty `error` finish ends the run with `None` when the output type allows it.

    Only Anthropic's `schema_enforcement_failed` is retried instead: see
    `test_anthropic_schema_enforcement_failed_retries_when_output_allows_none`.
    """

    def return_empty_error(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[], finish_reason='error', provider_details={'finish_reason': 'MALFORMED_FUNCTION_CALL'}
        )

    agent = Agent(FunctionModel(return_empty_error), output_type=[int, type(None)])

    result = await agent.run('hello')

    assert result.output is None


async def test_agent_allows_none_output_blank_text_response():
    """Test that Agent(output_type=str | None) succeeds on a response with only empty text.

    Some OpenAI-compatible gateways return a text output item with `text: null`, which the
    OpenAI adapter preserves as an empty `TextPart` so its ID can be round-tripped. A response
    whose only text is empty carries no text output, so it completes as `None` just like a
    response with no parts. Uses `FunctionModel` because no real provider emits this on demand.
    """

    async def blank_text_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('')])

    model = FunctionModel(function=blank_text_model)
    agent = Agent(model, output_type=str | None)

    result = await agent.run('hello')
    assert result.output is None
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='')],
                usage=RequestUsage(input_tokens=51),
                model_name='function:blank_text_model:',
                model_id='function:function:blank_text_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_agent_allows_none_output_blank_text_with_thinking():
    """Test that Agent(output_type=str | None) succeeds on empty text combined with thinking.

    Uses `FunctionModel` for the same reason as the blank-text-only test above.
    """

    async def blank_text_thinking_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(''), ThinkingPart(content='Nothing more to add.')])

    model = FunctionModel(function=blank_text_thinking_model)
    agent = Agent(model, output_type=str | None)

    result = await agent.run('hello')
    assert result.output is None


async def test_agent_blank_text_response_retries_without_none_output():
    """Test that a response with only empty text still triggers an output retry for plain `str`.

    Empty text is treated as no text output; when `None` is not an allowed output type, the
    agent asks the model to try again rather than accepting an empty answer. The retry feedback
    content is pinned so a retry issued for the wrong reason fails the test.
    """

    async def blank_text_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('')])

    model = FunctionModel(function=blank_text_model)
    agent = Agent(model, output_type=str)

    with capture_run_messages() as messages:
        with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
            await agent.run('hello')

    retry_request = messages[2]
    assert isinstance(retry_request, ModelRequest)
    assert retry_request.parts == snapshot(
        [
            RetryFeedbackPart(
                content='Please return text.',
                retry=RetryInfo(cause='no_output', attempt=1, max_retries=1),
                timestamp=IsNow(tz=UTC),
            )
        ]
    )


async def test_agent_blank_text_response_content_filter():
    """Test that empty text with `finish_reason='content_filter'` raises instead of returning `None`.

    A filtered-out response is not the model choosing silence, so it must not complete as `None`
    even when the output type allows it. Matches the behavior of a partless filtered response.
    """

    async def filtered_blank_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart('')],
            finish_reason='content_filter',
            provider_details={'finish_reason': 'content_filter'},
        )

    model = FunctionModel(function=filtered_blank_model)
    agent = Agent(model, output_type=str | None)

    with pytest.raises(
        ContentFilterError, match=re.escape("Content filter triggered. Finish reason: 'content_filter'")
    ):
        await agent.run('hello')


@pytest.mark.parametrize('output_type', [str, str | None])
async def test_agent_blank_text_response_token_limit(output_type: Any):
    """Test that empty text with `finish_reason='length'` raises the token limit error.

    A blank-text response cut off by the token limit is not a `None` result and retrying can't
    help, so it raises immediately, matching the partless and thinking-only cases.
    """

    async def truncated_blank_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('')], finish_reason='length')

    model = FunctionModel(function=truncated_blank_model)
    agent = Agent(model, output_type=output_type)

    with pytest.raises(UnexpectedModelBehavior, match='token limit'):
        await agent.run('hello')


async def test_run_stream_max_output_tokens_raises_unexpected_model_behavior(allow_model_requests: None):
    """A length-exhausted stream raises `UnexpectedModelBehavior` instead of silently finalizing `None`."""

    pytest.importorskip('openai')
    from openai.types import responses as resp
    from openai.types.responses.response import IncompleteDetails

    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .models.mock_openai import MockOpenAIResponses, response_message

    created_response = response_message([])
    created_response.status = 'in_progress'
    incomplete_response = created_response.model_copy(update={'status': 'incomplete'})
    incomplete_response.incomplete_details = IncompleteDetails(reason='max_output_tokens')

    mock_client = MockOpenAIResponses.create_mock_stream(
        [
            resp.ResponseCreatedEvent(
                response=created_response,
                type='response.created',
                sequence_number=0,
            ),
            resp.ResponseIncompleteEvent(
                response=incomplete_response,
                type='response.incomplete',
                sequence_number=1,
            ),
        ]
    )
    model = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model=model, output_type=str | None)

    with pytest.raises(UnexpectedModelBehavior, match='token limit'):
        async with agent.run_stream('hello'):
            pass


async def test_run_stream_content_filter_raises_content_filter_error(allow_model_requests: None):
    """A content-filtered stream raises `ContentFilterError`, matching the non-streaming path."""

    pytest.importorskip('openai')
    from openai.types import responses as resp
    from openai.types.responses.response import IncompleteDetails

    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    from .models.mock_openai import MockOpenAIResponses, response_message

    created_response = response_message([])
    created_response.status = 'in_progress'
    incomplete_response = created_response.model_copy(update={'status': 'incomplete'})
    incomplete_response.incomplete_details = IncompleteDetails(reason='content_filter')

    mock_client = MockOpenAIResponses.create_mock_stream(
        [
            resp.ResponseCreatedEvent(
                response=created_response,
                type='response.created',
                sequence_number=0,
            ),
            resp.ResponseIncompleteEvent(
                response=incomplete_response,
                type='response.incomplete',
                sequence_number=1,
            ),
        ]
    )
    model = OpenAIResponsesModel('gpt-4o', provider=OpenAIProvider(openai_client=mock_client))
    agent = Agent(model=model, output_type=str | None)

    with pytest.raises(
        ContentFilterError, match=re.escape("Content filter triggered. Finish reason: 'content_filter'")
    ):
        async with agent.run_stream('hello'):
            pass


async def test_agent_allows_none_output_after_tool():
    """Test that Agent(output_type=str | None) succeeds after tool call with no final text."""
    call_count = 0

    async def tool_then_empty_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='noop', args={}, tool_call_id='123')])
        return ModelResponse(parts=[])

    model = FunctionModel(function=tool_then_empty_model)
    agent = Agent(model, output_type=str | None)

    @agent.tool_plain
    def noop() -> str:
        return 'done'

    result = await agent.run('hello')
    assert result.output is None
    assert call_count == 2
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='noop', args={}, tool_call_id='123')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:tool_then_empty_model:',
                model_id='function:function:tool_then_empty_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='noop',
                        content='done',
                        tool_call_id='123',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
                model_name='function:tool_then_empty_model:',
                model_id='function:function:tool_then_empty_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_agent_allows_none_output_thinking_only():
    """Test that Agent(output_type=str | None) succeeds on a thinking-only response after a tool call.

    Some models emit only a ThinkingPart after completing the task via a tool call, with nothing to
    add. Forcing a retry only produces unnecessary follow-up text, so this is accepted as a None result.
    Uses FunctionModel because no real provider reliably emits a thinking-only final response on demand.
    """
    call_count = 0

    async def tool_then_thinking_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='noop', args={}, tool_call_id='123')])
        return ModelResponse(parts=[ThinkingPart(content='Task complete, nothing more to add.')])

    model = FunctionModel(function=tool_then_thinking_model)
    agent = Agent(model, output_type=str | None)

    @agent.tool_plain
    def noop() -> str:
        return 'done'

    result = await agent.run('hello')
    assert result.output is None
    assert call_count == 2
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='noop', args={}, tool_call_id='123')],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
                model_name='function:tool_then_thinking_model:',
                model_id='function:function:tool_then_thinking_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='noop',
                        content='done',
                        tool_call_id='123',
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ThinkingPart(content='Task complete, nothing more to add.')],
                usage=RequestUsage(input_tokens=52, output_tokens=9),
                model_name='function:tool_then_thinking_model:',
                model_id='function:function:tool_then_thinking_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_agent_allows_none_output_validator_called():
    """Test that output validators are called when returning None on empty response."""

    async def empty_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[])

    validator_called = False
    model = FunctionModel(function=empty_model)
    agent = Agent(model, output_type=str | None)

    @agent.output_validator
    async def validate_output(ctx: RunContext, output: str | None) -> str | None:
        nonlocal validator_called
        validator_called = True
        assert output is None
        return output

    result = await agent.run('hello')
    assert result.output is None
    assert validator_called
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=51),
                model_name='function:empty_model:',
                model_id='function:function:empty_model:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_agent_allows_none_output_validator_retry():
    """Test that output validator raising ModelRetry triggers a retry when output is None."""

    async def model_then_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[])
        return ModelResponse(parts=[TextPart(content='hello')])

    model = FunctionModel(function=model_then_text)
    agent = Agent(model, output_type=str | None)

    @agent.output_validator
    async def reject_none(ctx: RunContext, output: str | None) -> str | None:
        if output is None:
            raise ModelRetry('None not acceptable, please respond')
        return output

    result = await agent.run('hello')
    assert result.output == 'hello'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[],
                usage=RequestUsage(input_tokens=51),
                model_name='function:model_then_text:',
                model_id='function:function:model_then_text:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    RetryFeedbackPart(
                        content='None not acceptable, please respond',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='hello')],
                usage=RequestUsage(input_tokens=77, output_tokens=1),
                model_name='function:model_then_text:',
                model_id='function:function:model_then_text:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_agent_allows_none_output_validator_retries_are_limited():
    """An output validator that keeps rejecting `None` uses up the output retries like any other output retry."""
    retries_log: list[int] = []

    async def empty_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[])

    agent = Agent(FunctionModel(empty_model), output_type=str | None)

    @agent.output_validator
    async def reject_none(ctx: RunContext, output: str | None) -> str | None:
        retries_log.append(ctx.retry)
        raise ModelRetry('None not acceptable, please respond')

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(1\)'):
        await agent.run('hello')
    assert retries_log == [0, 1]


async def test_agent_still_fails_if_none_not_allowed():
    """Test that Agent(output_type=str) still fails on empty response."""

    async def empty_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[])

    model = FunctionModel(function=empty_model)
    agent = Agent(model, output_type=str)

    with pytest.raises(UnexpectedModelBehavior, match='Exceeded maximum output retries'):
        await agent.run('hello')


def test_agent_output_type_bare_none_error():
    """Test that Agent(output_type=None) raises a clear error."""
    with pytest.raises(UserError, match='At least one output type must be provided other than `None`'):
        Agent('test', output_type=None)


async def test_agent_allows_none_output_tool_mode_none_via_tool():
    """Test that `int | None` exposes a separate `final_result_None` tool the model can call."""
    seen_tool_names: list[str] = []

    async def call_none_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        seen_tool_names[:] = [t.name for t in info.output_tools]
        none_tool = next(t for t in info.output_tools if t.name.endswith('_None'))
        return ModelResponse(
            parts=[ToolCallPart(tool_name=none_tool.name, args={'response': None}, tool_call_id='pyd_ai_id')]
        )

    agent = Agent(FunctionModel(function=call_none_tool), output_type=int | None)
    result = await agent.run('hello')
    assert result.output is None
    assert seen_tool_names == snapshot(['final_result_int', 'final_result_None'])
    # `NoneType` is Python's name for the type; the model is offered the name the user wrote.
    assert 'final_result_NoneType' not in seen_tool_names


async def test_agent_allows_none_output_tool_mode_int_via_tool():
    """Test that `int | None` still resolves the int branch via the int tool."""

    async def call_int_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        int_tool = next(t for t in info.output_tools if t.name == 'final_result_int')
        return ModelResponse(
            parts=[ToolCallPart(tool_name=int_tool.name, args={'response': 42}, tool_call_id='pyd_ai_id')]
        )

    agent = Agent(FunctionModel(function=call_int_tool), output_type=int | None)
    result = await agent.run('hello')
    assert result.output == 42


async def test_agent_allows_none_output_tool_mode_empty_response():
    """Test that `int | None` still falls back to `None` on an empty response."""

    async def empty(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[])

    agent = Agent(FunctionModel(function=empty), output_type=int | None)
    result = await agent.run('hello')
    assert result.output is None


async def test_agent_allows_none_output_native_structured_none():
    """Test that `NativeOutput(int | None)` returns `None` when the model emits the `None` branch."""

    async def native_none(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content=json.dumps({'result': {'kind': 'None', 'data': {'response': None}}}))]
        )

    agent = Agent(FunctionModel(function=native_none), output_type=NativeOutput([int, type(None)]))
    result = await agent.run('hello')
    assert result.output is None


async def test_agent_allows_none_output_prompted_structured_none():
    """Test that `PromptedOutput(int | None)` returns `None` when the model emits the `None` branch."""

    async def prompted_none(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart(content=json.dumps({'result': {'kind': 'None', 'data': {'response': None}}}))]
        )

    agent = Agent(FunctionModel(function=prompted_none), output_type=PromptedOutput([int, type(None)]))
    result = await agent.run('hello')
    assert result.output is None


async def test_agent_allows_none_output_tool_output_union_null():
    """Test that `ToolOutput(int | None)` accepts a JSON `null` via the tool's `anyOf` schema."""

    async def call_final_result(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args={'response': None}, tool_call_id='pyd_ai_id')]
        )

    agent = Agent(FunctionModel(function=call_final_result), output_type=ToolOutput(int | None))
    result = await agent.run('hello')
    assert result.output is None


async def test_agent_allows_none_output_explicit_none_tool():
    """Test that `[ToolOutput(int), ToolOutput(type(None))]` surfaces one tool per type."""

    async def call_none_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result_None', args={'response': None}, tool_call_id='pyd_ai_id')]
        )

    agent = Agent(
        FunctionModel(function=call_none_tool),
        output_type=[ToolOutput(int), ToolOutput(type(None))],
    )
    result = await agent.run('hello')
    assert result.output is None


# region Dynamic model_settings


def _text_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart('response')])


def _model_with_settings(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    max_tokens = info.model_settings.get('max_tokens') if info.model_settings else None
    temperature = info.model_settings.get('temperature') if info.model_settings else None
    return ModelResponse(parts=[TextPart(f'max_tokens={max_tokens} temperature={temperature}')])


class TestCallableAgentLevelSettings:
    """Test agent-level callable model_settings."""

    def test_callable_agent_settings(self):
        def dynamic_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(max_tokens=200)

        agent = Agent(FunctionModel(_model_with_settings), model_settings=dynamic_settings)
        result = agent.run_sync('Hello')
        assert result.output == 'max_tokens=200 temperature=None'

    def test_callable_receives_run_context(self):
        contexts: list[RunContext[str]] = []

        def dynamic_settings(ctx: RunContext[str]) -> ModelSettings:
            contexts.append(ctx)
            return ModelSettings(max_tokens=50)

        agent = Agent(FunctionModel(_text_model), deps_type=str, model_settings=dynamic_settings)
        agent.run_sync('Hello', deps='test-deps')

        assert len(contexts) >= 1
        assert contexts[0].deps == 'test-deps'

    def test_callable_sees_model_settings_from_model(self):
        """The callable should see `ctx.model_settings` set to the model's base settings."""
        seen_settings: list[ModelSettings | RealtimeModelSettings | None] = []

        def dynamic_settings(ctx: RunContext) -> ModelSettings:
            seen_settings.append(ctx.model_settings)
            return ModelSettings(max_tokens=100)

        # FunctionModel has no settings (None), so ctx.model_settings should be None
        agent = Agent(FunctionModel(_text_model), model_settings=dynamic_settings)
        agent.run_sync('Hello')

        assert len(seen_settings) >= 1
        assert seen_settings[0] is None


class TestCallableRunLevelSettings:
    """Test run-level callable model_settings."""

    def test_callable_run_settings(self):
        def dynamic_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(temperature=0.9)

        agent = Agent(FunctionModel(_model_with_settings))
        result = agent.run_sync('Hello', model_settings=dynamic_settings)
        assert result.output == 'max_tokens=None temperature=0.9'

    def test_callable_run_sees_merged_agent_settings(self):
        """Run-level callable should see merged model+agent settings via ctx.model_settings."""
        seen_settings: list[ModelSettings | RealtimeModelSettings | None] = []

        def run_settings(ctx: RunContext) -> ModelSettings:
            seen_settings.append(ctx.model_settings)
            return ModelSettings(temperature=0.5)

        agent = Agent(FunctionModel(_text_model), model_settings=ModelSettings(max_tokens=100))
        agent.run_sync('Hello', model_settings=run_settings)

        assert len(seen_settings) >= 1
        assert seen_settings[0] is not None
        assert seen_settings[0].get('max_tokens') == 100


class TestMixedStaticAndCallableSettings:
    """Test mixing static and callable model_settings."""

    def test_static_agent_callable_run(self):
        def run_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(temperature=0.8)

        agent = Agent(
            FunctionModel(_model_with_settings),
            model_settings=ModelSettings(max_tokens=100),
        )
        result = agent.run_sync('Hello', model_settings=run_settings)
        assert result.output == 'max_tokens=100 temperature=0.8'

    def test_callable_agent_static_run(self):
        def agent_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(max_tokens=150)

        agent = Agent(FunctionModel(_model_with_settings), model_settings=agent_settings)
        result = agent.run_sync('Hello', model_settings=ModelSettings(temperature=0.6))
        assert result.output == 'max_tokens=150 temperature=0.6'

    def test_callable_agent_callable_run(self):
        def agent_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(max_tokens=200)

        def run_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(temperature=0.4)

        agent = Agent(FunctionModel(_model_with_settings), model_settings=agent_settings)
        result = agent.run_sync('Hello', model_settings=run_settings)
        assert result.output == 'max_tokens=200 temperature=0.4'


class TestPerStepSettingsResolution:
    """Test that callable model_settings is called before each model request."""

    def test_called_each_step(self):
        call_count = 0
        step_numbers: list[int] = []

        def dynamic_settings(ctx: RunContext) -> ModelSettings:
            nonlocal call_count
            call_count += 1
            step_numbers.append(ctx.run_step)
            return ModelSettings(max_tokens=100)

        def multi_step_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('my_tool', args='{"x": 1}')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(multi_step_model), model_settings=dynamic_settings)

        @agent.tool_plain
        def my_tool(x: int) -> str:
            return f'result-{x}'

        agent.run_sync('Hello')

        assert call_count >= 2
        assert step_numbers == sorted(step_numbers)

    def test_step_dependent_settings(self):
        """Settings can vary based on run_step."""

        def step_dependent_settings(ctx: RunContext) -> ModelSettings:
            if ctx.run_step <= 1:
                return ModelSettings(max_tokens=100)
            return ModelSettings(max_tokens=500)

        settings_per_step: list[tuple[int, int | None]] = []

        def tracking_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            max_tokens = info.model_settings.get('max_tokens') if info.model_settings else None
            step = len(messages)
            settings_per_step.append((step, max_tokens))
            if step == 1:
                return ModelResponse(parts=[ToolCallPart('my_tool', args='{"x": 1}')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(FunctionModel(tracking_model), model_settings=step_dependent_settings)

        @agent.tool_plain
        def my_tool(x: int) -> str:
            return f'result-{x}'

        agent.run_sync('Hello')

        assert settings_per_step[0][1] == 100
        assert settings_per_step[1][1] == 500


class TestDynamicSettingsPrecedence:
    """Test that run > agent > model precedence is maintained with callables."""

    def test_callable_run_overrides_callable_agent(self):
        def agent_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(temperature=0.2)

        def run_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(temperature=0.8)

        agent = Agent(FunctionModel(_model_with_settings), model_settings=agent_settings)
        result = agent.run_sync('Hello', model_settings=run_settings)
        assert result.output == 'max_tokens=None temperature=0.8'


class TestOverrideWithModelSettings:
    """Test the override() context manager with model_settings."""

    def test_override_with_static(self):
        agent = Agent(FunctionModel(_model_with_settings))

        with agent.override(model_settings=ModelSettings(max_tokens=42)):
            result = agent.run_sync('Hello')
            assert result.output == 'max_tokens=42 temperature=None'

    def test_override_with_callable(self):
        def override_settings(ctx: RunContext) -> ModelSettings:
            return ModelSettings(max_tokens=99)

        agent = Agent(FunctionModel(_model_with_settings))

        with agent.override(model_settings=override_settings):
            result = agent.run_sync('Hello')
            assert result.output == 'max_tokens=99 temperature=None'

    def test_override_replaces_agent_settings(self):
        """Override model_settings should replace agent-level settings."""
        agent = Agent(
            FunctionModel(_model_with_settings),
            model_settings=ModelSettings(max_tokens=100, temperature=0.5),
        )

        with agent.override(model_settings=ModelSettings(max_tokens=42)):
            result = agent.run_sync('Hello')
            assert result.output == 'max_tokens=42 temperature=None'

    def test_override_ignores_run_settings(self):
        """When override is set, run-level model_settings should be ignored."""
        agent = Agent(FunctionModel(_model_with_settings))

        with agent.override(model_settings=ModelSettings(max_tokens=42)):
            result = agent.run_sync('Hello', model_settings=ModelSettings(temperature=0.9))
            assert result.output == 'max_tokens=42 temperature=None'

    def test_override_resets_after_context(self):
        """After exiting override context, original settings should be restored."""
        agent = Agent(
            FunctionModel(_model_with_settings),
            model_settings=ModelSettings(max_tokens=100),
        )

        with agent.override(model_settings=ModelSettings(max_tokens=42)):
            result = agent.run_sync('Hello')
            assert result.output == 'max_tokens=42 temperature=None'

        result = agent.run_sync('Hello')
        assert result.output == 'max_tokens=100 temperature=None'


def test_output_validator_retry_consistency_across_paths():
    """Output validators see global retry info, matching the text-output path.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/4385:
    the text path sets ctx.retry/max_retries to the global output retry counter,
    but the tool-output path was using the per-tool counter, causing inconsistent
    ctx.retry and ctx.max_retries values in @agent.output_validator.

    Using `ToolOutput(max_retries=5)` with `retries={'output': 2}` exposes the bug:
    without the fix, the validator would see max_retries=5 (per-tool value)
    instead of max_retries=2 (global output retry budget, matching the text path).
    """
    retries_log: list[int] = []
    max_retries_log: list[int] = []

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"a": 1, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(
        FunctionModel(return_model),
        output_type=ToolOutput(Foo, max_retries=5),
        retries={'output': 2},
    )

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Foo) -> Foo:
        retries_log.append(ctx.retry)
        max_retries_log.append(ctx.max_retries)
        if ctx.retry == 2:
            return o
        raise ModelRetry(f'Retry {ctx.retry}')

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)

    assert retries_log == [0, 1, 2]
    assert max_retries_log == [2, 2, 2]


def test_output_validator_exceeds_output_retries():
    """Output validator that never succeeds should respect output_retries limit.

    When the output_validator always raises ModelRetry, the agent should stop
    after output_retries attempts. The per-tool limit from ToolManager enforces
    this via output_retries flowing into ToolsetTool.max_retries.
    """
    retries_log: list[int] = []

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"a": 1, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(
        FunctionModel(return_model),
        output_type=ToolOutput(Foo),
        retries={'output': 2},
    )

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Foo) -> Foo:
        retries_log.append(ctx.retry)
        raise ModelRetry(f'Retry {ctx.retry}')

    with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(2\)'):
        agent.run_sync('Hello')

    assert retries_log == [0, 1, 2]


async def test_concurrent_runs_output_retry_isolation():
    """Concurrent runs on the same agent must not share output retry state.

    OutputToolset.for_run_step returns a shallow copy so each run gets
    isolated _output_retry_count values across await points.
    """
    retries_by_run: dict[str, list[int]] = {'fast': [], 'slow': []}

    call_count = 0

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        assert info.output_tools is not None
        args_json = '{"a": 1, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(
        FunctionModel(return_model),
        output_type=ToolOutput(Foo),
        retries={'output': 3},
    )

    @agent.output_validator
    async def validate_output(ctx: RunContext, o: Foo) -> Foo:
        # Use the prompt to identify which run this is
        run_id = 'slow' if 'slow' in (ctx.prompt or '') else 'fast'
        retries_by_run[run_id].append(ctx.retry)
        if ctx.retry < 2:
            if run_id == 'slow':
                await asyncio.sleep(0.05)
            raise ModelRetry(f'{run_id} retry {ctx.retry}')
        return o

    result_fast, result_slow = await asyncio.gather(
        agent.run('fast'),
        agent.run('slow'),
    )

    assert isinstance(result_fast.output, Foo)
    assert isinstance(result_slow.output, Foo)
    assert retries_by_run['fast'] == [0, 1, 2]
    assert retries_by_run['slow'] == [0, 1, 2]


def test_output_validator_retry_counter_with_tool_switch():
    """Global retry counter tracks across output tool switches.

    When the model switches from one output tool to another, the global
    retry counter (visible to output validators via ctx.retry) keeps
    incrementing. Each tool's per-tool counter is independent.
    """
    validator_retries: list[int] = []
    validator_max_retries: list[int] = []

    def output_a(value: str) -> str:
        return value

    def output_b(value: str) -> str:
        return value

    call_count = 0

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        assert info.output_tools is not None
        tool_names: dict[str, str] = {}
        tool_names.update({t.name: t.name for t in info.output_tools})

        name_a = next(n for n in tool_names if 'output_a' in n)
        name_b = next(n for n in tool_names if 'output_b' in n)

        call_count += 1
        # First call: output_b (will fail validation), second+: output_a
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(name_b, '{"value": "x"}')])
        return ModelResponse(parts=[ToolCallPart(name_a, '{"value": "hello"}')])

    agent = Agent(
        FunctionModel(return_model),
        output_type=[
            ToolOutput(output_a, max_retries=3),
            ToolOutput(output_b, max_retries=1),
        ],
        retries={'tools': 0, 'output': 0},
    )

    @agent.output_validator
    def validate_output(ctx: RunContext, o: str) -> str:
        validator_retries.append(ctx.retry)
        validator_max_retries.append(ctx.max_retries)
        if ctx.retry < 2:
            raise ModelRetry(f'Retry {ctx.retry}')
        return o

    result = agent.run_sync('Hello')
    assert result.output == 'hello'

    # Global retry counter increments across tool switches
    assert validator_retries == [0, 1, 2]
    # max_retries reflects the agent-level default (0) since output_retries not set
    assert validator_max_retries == [0, 0, 0]


def test_output_tool_validation_vs_execution_retry_counting():
    """Both validation failures and execution failures increment the global retry counter.

    Validation failure (bad args from model) and execution failure (ModelRetry from
    output function) both go through process_tool_calls and should both increment
    ctx.state.output_retries_used for output validator context tracking.
    """
    validator_retries: list[int] = []
    call_count = 0

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        assert info.output_tools is not None
        call_count += 1
        tool_name = info.output_tools[0].name
        # First call: send invalid args (validation failure path)
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name, '{"bad_field": 1}')])
        # Subsequent calls: send valid args (execution path)
        return ModelResponse(parts=[ToolCallPart(tool_name, '{"a": 1, "b": "foo"}')])

    agent = Agent(
        FunctionModel(return_model),
        output_type=ToolOutput(Foo),
        retries={'output': 5},
    )

    @agent.output_validator
    def validate_output(ctx: RunContext, o: Foo) -> Foo:
        validator_retries.append(ctx.retry)
        if ctx.retry < 2:
            raise ModelRetry(f'Retry {ctx.retry}')
        return o

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)

    # retry 0: never reached validator (validation failure from bad args)
    # retry 1: reached validator, raised ModelRetry (execution failure)
    # retry 2: reached validator, succeeded
    assert validator_retries == [1, 2]


@dataclass(kw_only=True)
class OutputRetryBudgetCase:
    """One row in the output-retry budget precedence matrix.

    `init`/`override`/`run` flow into `Agent(...)`, `agent.override(...)`, and
    `agent.run_sync(...)` respectively. The test asserts the effective budget
    by exhausting it with an always-retrying output_validator and confirming
    the validator saw exactly `range(expected_budget + 1)` invocations.

    All cases run on the tool-output path; text-path parity has its own test
    (`test_text_path_honors_output_retry_budget`) below.
    """

    id: str
    init: dict[str, Any]
    override: dict[str, Any] | None
    run: dict[str, Any]
    expected_budget: int
    expects_deprecation_warning: bool


OUTPUT_RETRY_BUDGET_CASES = [
    OutputRetryBudgetCase(
        id='run-arg-caps-agent-default',
        init={'retries': {'output': 5}},
        override=None,
        run={'retries': 2},
        expected_budget=2,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='run-arg-beats-spec',
        init={'retries': {'output': 5}},
        override=None,
        run={'retries': 2, 'spec': {'retries': {'output': 4}}},
        expected_budget=2,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='spec-only-beats-agent-default',
        init={'retries': {'output': 5}},
        override=None,
        run={'spec': {'retries': {'output': 2}}},
        expected_budget=2,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='override-kwarg-caps-agent-default',
        init={'retries': {'output': 5}},
        override={'retries': 2},
        run={},
        expected_budget=2,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='override-spec-honored',
        init={'retries': {'output': 5}},
        override={'spec': {'retries': {'output': 2}}},
        run={},
        expected_budget=2,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='override-beats-run-arg',
        init={'retries': {'output': 5}},
        override={'retries': 1},
        run={'retries': 10},
        expected_budget=1,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='int-retries-sets-both',
        init={'retries': 5},
        override=None,
        run={},
        expected_budget=5,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='dict-tools-only-keeps-output-default',
        init={'retries': {'tools': 5}},
        override=None,
        run={},
        expected_budget=1,
        expects_deprecation_warning=False,
    ),
    OutputRetryBudgetCase(
        id='dict-sets-both-independently',
        init={'retries': {'tools': 3, 'output': 5}},
        override=None,
        run={},
        expected_budget=5,
        expects_deprecation_warning=False,
    ),
]


@pytest.mark.parametrize('case', OUTPUT_RETRY_BUDGET_CASES, ids=lambda c: c.id)
def test_output_retry_budget_resolution(case: OutputRetryBudgetCase):
    """Effective output-retry budget = override > run arg > spec > agent default.

    Exhausts the resolved budget with an always-retrying output_validator and asserts the
    validator saw `range(expected_budget + 1)` invocations and the exhaustion error reports
    the expected budget.
    """
    retries_log: list[int] = []

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"a": 1, "b": "foo"}')])

    agent = Agent(FunctionModel(return_model), output_type=ToolOutput(Foo), **case.init)

    @agent.output_validator
    def always_retry(ctx: RunContext, o: Foo) -> Foo:
        retries_log.append(ctx.retry)
        raise ModelRetry(f'retry {ctx.retry}')

    expected_msg = rf'Exceeded maximum output retries \({case.expected_budget}\)'
    override_ctx = agent.override(**case.override) if case.override is not None else nullcontext()

    with override_ctx:
        with pytest.raises(OutputRetriesExceeded, match=expected_msg):
            agent.run_sync('Hello', **case.run)

    assert retries_log == list(range(case.expected_budget + 1))


def test_text_path_honors_output_retry_budget():
    """Parity check: the text-output path enforces the run-level output retry override too.

    The matrix above runs on the tool-output path; this test verifies the same precedence applies
    when the model returns a `TextPart` and the agent's `output_type` is `str`.
    """
    retries_log: list[int] = []

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('hello')])

    agent = Agent(FunctionModel(return_model), output_type=str, retries={'output': 5})

    @agent.output_validator
    def always_retry(ctx: RunContext, o: str) -> str:
        retries_log.append(ctx.retry)
        raise ModelRetry(f'retry {ctx.retry}')

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(2\)'):
        agent.run_sync('Hello', retries={'output': 2})

    assert retries_log == [0, 1, 2]


def test_run_level_output_retry_override_without_validators():
    """Run-level output retry override takes effect and isolates from the shared agent-level toolset
    even when no output_validator is registered.

    Exercises the shared-toolset clone branch: with `output_schema == self._output_schema` and no
    output_validators registered, `Agent.iter` must clone the shared `self._output_toolset` before
    mutating `max_retries` so the agent-level toolset retains its original budget for subsequent runs.
    Enforcement runs through `ToolManager._check_max_retries` (per-tool), not `consume_output_retry`.
    """
    call_count = 0

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        assert info.output_tools is not None
        # Always return invalid args → output function raises ModelRetry via validation path
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"bad_field": 1}')])

    agent = Agent(FunctionModel(return_model), output_type=ToolOutput(Foo), retries={'output': 10})
    shared_toolset = agent._output_toolset  # pyright: ignore[reportPrivateUsage]
    assert shared_toolset is not None
    assert shared_toolset.max_retries == 10

    with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(2\)'):
        agent.run_sync('Hello', retries={'output': 2})

    # 3 attempts: initial + 2 retries, capped by the run override at 2 (not the agent default 10)
    assert call_count == 3
    # The shared agent-level toolset's `max_retries` was preserved — confirms the run cloned before mutating.
    assert shared_toolset.max_retries == 10


def test_from_spec_preserves_zero_retry_budgets():
    output_call_count = 0

    def output_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal output_call_count
        output_call_count += 1
        assert info.output_tools is not None
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"bad_field": 1}')])

    output_agent = Agent.from_spec(
        {'model': 'test', 'retries': {'output': 0}},
        model=FunctionModel(output_model),
        output_type=ToolOutput(Foo),
    )

    with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(0\)'):
        output_agent.run_sync('Hello')

    assert output_call_count == 1

    tool_call_count = 0

    def tool_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal tool_call_count
        tool_call_count += 1
        if tool_call_count == 1:
            return ModelResponse(parts=[ToolCallPart('plain_tool', '{"bad_field": 1}')])
        if tool_call_count == 2:
            return ModelResponse(parts=[ToolCallPart('plain_tool', '{"x": 1}')])
        return ModelResponse(parts=[TextPart('done')])

    tool_agent = Agent.from_spec(
        {'model': 'test', 'retries': {'tools': 0}},
        model=FunctionModel(tool_model),
    )

    @tool_agent.tool_plain
    def plain_tool(x: int) -> str:
        return str(x)

    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'plain_tool' exceeded max retries count of 0"):
        tool_agent.run_sync('Hello')

    result = tool_agent.run_sync('Hello again')
    assert result.output == 'done'
    assert tool_call_count == 3


@dataclass(kw_only=True)
class ToolRetryBudgetCase:
    """One row in the tool-retry budget precedence matrix.

    `init`/`override`/`run` flow into `Agent(...)`, `agent.override(...)`, and `agent.run_sync(...)`.
    A tool with no explicit `retries=` always raises `ModelRetry`, so the test exhausts the resolved
    budget and asserts the tool function was called `expected_budget + 1` times (initial + retries)
    and the exhaustion error reports the expected budget.
    """

    id: str
    init: dict[str, Any]
    override: dict[str, Any] | None
    run: dict[str, Any]
    expected_budget: int


TOOL_RETRY_BUDGET_CASES = [
    ToolRetryBudgetCase(
        id='run-dict-overrides-agent-default',
        init={'retries': {'tools': 1}},
        override=None,
        run={'retries': {'tools': 3}},
        expected_budget=3,
    ),
    ToolRetryBudgetCase(
        id='run-dict-beats-spec',
        init={'retries': {'tools': 1}},
        override=None,
        run={'retries': {'tools': 3}, 'spec': {'retries': {'tools': 5}}},
        expected_budget=3,
    ),
    ToolRetryBudgetCase(
        id='spec-only-beats-agent-default',
        init={'retries': {'tools': 1}},
        override=None,
        run={'spec': {'retries': {'tools': 2}}},
        expected_budget=2,
    ),
    ToolRetryBudgetCase(
        id='override-dict-beats-agent-default',
        init={'retries': {'tools': 1}},
        override={'retries': {'tools': 2}},
        run={},
        expected_budget=2,
    ),
    ToolRetryBudgetCase(
        id='override-spec-honored',
        init={'retries': {'tools': 1}},
        override={'spec': {'retries': {'tools': 2}}},
        run={},
        expected_budget=2,
    ),
    ToolRetryBudgetCase(
        id='override-dict-beats-override-spec',
        init={'retries': {'tools': 1}},
        override={'retries': {'tools': 2}, 'spec': {'retries': {'tools': 5}}},
        run={},
        expected_budget=2,
    ),
    ToolRetryBudgetCase(
        id='override-beats-run-arg',
        init={'retries': {'tools': 1}},
        override={'retries': {'tools': 1}},
        run={'retries': {'tools': 10}},
        expected_budget=1,
    ),
    # A bare `int` overrides both budgets at every run-time call site (kwarg, spec, override),
    # matching construction-time `Agent(retries=N)` — so it lifts the tool budget too.
    ToolRetryBudgetCase(
        id='int-run-arg-overrides-tool-budget',
        init={'retries': {'tools': 2}},
        override=None,
        run={'retries': 9},
        expected_budget=9,
    ),
    ToolRetryBudgetCase(
        id='int-spec-overrides-tool-budget',
        init={'retries': {'tools': 2}},
        override=None,
        run={'spec': {'retries': 9}},
        expected_budget=9,
    ),
    ToolRetryBudgetCase(
        id='int-override-overrides-tool-budget',
        init={'retries': {'tools': 2}},
        override={'retries': 9},
        run={},
        expected_budget=9,
    ),
    # A `0` budget must survive resolution as "no retries", not be dropped as falsy and fall back to
    # the agent default (the zero-as-falsy footgun): once via the run arg, once via `override()`.
    ToolRetryBudgetCase(
        id='run-dict-zero-overrides-agent-default',
        init={'retries': {'tools': 5}},
        override=None,
        run={'retries': {'tools': 0}},
        expected_budget=0,
    ),
    ToolRetryBudgetCase(
        id='override-dict-zero-overrides-agent-default',
        init={'retries': {'tools': 5}},
        override={'retries': {'tools': 0}},
        run={},
        expected_budget=0,
    ),
]


@pytest.mark.parametrize('case', TOOL_RETRY_BUDGET_CASES, ids=lambda c: c.id)
def test_tool_retry_budget_resolution(case: ToolRetryBudgetCase):
    """Effective tool-retry budget = override > run arg > spec > agent default.

    A bare `int` at run/override/spec time overrides both budgets, so it lifts the tool budget too
    (the `int-*-overrides-tool-budget` cases).
    """
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('flaky', {})])

    agent = Agent(FunctionModel(model_fn), **case.init)

    @agent.tool_plain
    def flaky() -> str:
        nonlocal call_count
        call_count += 1
        raise ModelRetry('again')

    expected_msg = rf"Tool 'flaky' exceeded max retries count of {case.expected_budget}"
    override_ctx = agent.override(**case.override) if case.override is not None else nullcontext()

    with override_ctx:
        with pytest.raises(UnexpectedModelBehavior, match=expected_msg):
            agent.run_sync('Hello', **case.run)

    assert call_count == case.expected_budget + 1


@pytest.mark.parametrize('retries', [-1, {'tools': -1}], ids=['int', 'dict'])
def test_negative_tool_retries_raises_immediately(retries: int | AgentRetries):
    """A negative tool-retry budget stops on the first failure instead of looping forever.

    The counter starts at 0 and only grows, so an `== budget` check would never fire on a negative
    target; the `>=` check raises immediately. `request_limit` is a safety net so a regression that
    reintroduced the loop fails fast rather than hanging.
    """
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('flaky', {})])

    agent = Agent(FunctionModel(model_fn), retries=retries)

    @agent.tool_plain
    def flaky() -> str:
        nonlocal call_count
        call_count += 1
        raise ModelRetry('again')

    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'flaky' exceeded max retries count of -1"):
        agent.run_sync('Hello', usage_limits=UsageLimits(request_limit=10))

    assert call_count == 1


def test_run_level_tool_retry_override_preserves_explicit_budgets():
    """A run-level `retries={'tools': N}` overrides the agent default for a tool with no explicit
    budget — including one on a user-provided `FunctionToolset()` that itself sets no `max_retries`
    (the inheritance path) — but does NOT clobber an explicit per-tool `@agent.tool(retries=...)` or
    per-toolset `FunctionToolset(max_retries=...)` budget."""
    counts = {'default_tool': 0, 'explicit_tool': 0, 'toolset_tool': 0, 'inheriting_toolset_tool': 0}
    target = ''

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(target, {})])

    explicit_toolset = FunctionToolset[object](max_retries=4)

    @explicit_toolset.tool_plain
    def toolset_tool() -> str:
        counts['toolset_tool'] += 1
        raise ModelRetry('again')

    inheriting_toolset = FunctionToolset[object]()

    @inheriting_toolset.tool_plain
    def inheriting_toolset_tool() -> str:
        counts['inheriting_toolset_tool'] += 1
        raise ModelRetry('again')

    agent = Agent(FunctionModel(model_fn), toolsets=[explicit_toolset, inheriting_toolset], retries={'tools': 1})

    @agent.tool_plain
    def default_tool() -> str:
        counts['default_tool'] += 1
        raise ModelRetry('again')

    @agent.tool_plain(retries=5)
    def explicit_tool() -> str:
        counts['explicit_tool'] += 1
        raise ModelRetry('again')

    # No explicit budget → the run override (3) applies, beating the agent default (1).
    target = 'default_tool'
    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'default_tool' exceeded max retries count of 3"):
        agent.run_sync('Hello', retries={'tools': 3})
    assert counts['default_tool'] == 4

    # Explicit per-tool budget (5) is enforced regardless of the run override (3).
    target = 'explicit_tool'
    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'explicit_tool' exceeded max retries count of 5"):
        agent.run_sync('Hello', retries={'tools': 3})
    assert counts['explicit_tool'] == 6

    # Explicit per-toolset budget (4) is enforced regardless of the run override (3).
    target = 'toolset_tool'
    with pytest.raises(UnexpectedModelBehavior, match=r"Tool 'toolset_tool' exceeded max retries count of 4"):
        agent.run_sync('Hello', retries={'tools': 3})
    assert counts['toolset_tool'] == 5

    # A user toolset with no explicit budget inherits the run override (3) via `ToolManager.default_max_retries`.
    target = 'inheriting_toolset_tool'
    with pytest.raises(
        UnexpectedModelBehavior, match=r"Tool 'inheriting_toolset_tool' exceeded max retries count of 3"
    ):
        agent.run_sync('Hello', retries={'tools': 3})
    assert counts['inheriting_toolset_tool'] == 4


def test_wrapper_override_forwards_retries():
    call_count = 0

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        assert info.output_tools is not None
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, '{"bad_field": 1}')])

    agent = Agent(FunctionModel(return_model), output_type=ToolOutput(Foo), retries={'output': 3})
    wrapped = WrapperAgent(agent)

    with wrapped.override(retries=0):
        with pytest.raises(OutputRetriesExceeded, match=r'Exceeded maximum output retries \(0\)'):
            wrapped.run_sync('Hello')

    assert call_count == 1


@pytest.mark.parametrize(
    'kwargs',
    [
        {},
        {'retries': 5},
        {'retries': {'tools': 5}},
        {'retries': {'output': 5}},
        {'retries': {'tools': 5, 'output': 3}},
    ],
    ids=[
        'no-kwargs',
        'int-retries',
        'dict-tools-only',
        'dict-output-only',
        'dict-both',
    ],
)
def test_agent_init_retries(kwargs: dict[str, Any]):
    """The `retries: int | AgentRetries` API accepts shared and per-category budgets."""
    Agent('test', **kwargs)


def test_unknown_tool_with_valid_tool_does_not_exhaust_retries():
    """Unknown tool calls should not increment the global retry counter.

    When the model returns both an unknown tool and a valid tool in the same
    response, the unknown tool is handled via per-tool retries (ModelRetry)
    downstream. The global retry counter should only reflect output validation
    retries, not unknown-tool retries, so valid tools keep working.

    We set retries=2 (per-tool max for unknown tools) and retries={'output': 1}
    (global max for output validation) to isolate the bug: per-tool retries
    allow 2 rounds of the unknown tool, but the old code's global increment
    would exhaust the output retry budget after just 2 rounds.
    """
    call_count = 0

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            return ModelResponse(
                parts=[
                    ToolCallPart('nonexistent_tool', '{}'),
                    ToolCallPart('valid_tool', '{"x": 1}'),
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_function), retries={'tools': 2, 'output': 1})

    @agent.tool_plain
    def valid_tool(x: int) -> str:
        return f'result={x}'

    result = agent.run_sync('Hello')
    assert result.output == 'done'
    assert call_count == 3


# endregion


# region Image output validators


async def test_image_output_validators_run():
    """Test that output validators are called and can modify image output."""

    def return_image(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[FilePart(content=BinaryImage(data=b'original', media_type='image/png'))])

    image_profile = ModelProfile(supports_image_output=True)
    agent = Agent(FunctionModel(return_image, profile=image_profile), output_type=BinaryImage)

    @agent.output_validator
    def validate_output(ctx: RunContext, output: BinaryImage) -> BinaryImage:
        return BinaryImage(data=b'modified', media_type=output.media_type)

    result = await agent.run('Give me an image')
    assert isinstance(result.output, BinaryImage)
    assert result.output.data == b'modified', 'validator should be able to modify the output'
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Give me an image', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[FilePart(content=BinaryImage(data=b'original', media_type='image/png'))],
                usage=RequestUsage(input_tokens=54, output_tokens=8),
                model_name='function:return_image:',
                model_id='function:function:return_image:',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_image_output_validator_model_retry():
    """Test that ModelRetry from image validator raises UnexpectedModelBehavior in streaming."""

    class ImageStreamedResponse(StreamedResponse):
        async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
            self._usage = RequestUsage()
            yield self._parts_manager.handle_part(
                vendor_part_id=0,
                part=FilePart(content=BinaryImage(data=b'fake-png', media_type='image/png')),
            )

        @property
        def model_name(self) -> str:
            return 'image-model'

        @property
        def provider_name(self) -> str:
            return 'test'

        @property
        def provider_url(self) -> str:
            return 'https://test.example.com'

        @property
        def timestamp(self) -> datetime:
            return datetime(2024, 1, 1)

    class ImageStreamModel(Model):
        @property
        def system(self) -> str:
            return 'test'

        @property
        def model_name(self) -> str:
            return 'image-model'

        @property
        def base_url(self) -> str:
            return 'https://test.example.com'

        async def request(  # pragma: no cover
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            return ModelResponse(parts=[FilePart(content=BinaryImage(data=b'fake-png', media_type='image/png'))])

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            yield ImageStreamedResponse(model_request_parameters=model_request_parameters)

    image_profile = ModelProfile(supports_image_output=True)
    agent = Agent(ImageStreamModel(profile=image_profile), output_type=BinaryImage)

    @agent.output_validator
    def validate_output(ctx: RunContext, output: BinaryImage) -> BinaryImage:
        raise ModelRetry('image validation failed')

    with pytest.raises(
        UnexpectedModelBehavior,
        match='Output validation failed during streaming, and retries are not supported',
    ):
        async with agent.run_stream('Give me an image') as stream:
            await stream.get_output()


async def test_image_output_validators_run_stream():
    """Test that output validators are called and can modify image output during streaming."""

    class ImageStreamedResponse(StreamedResponse):
        async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
            self._usage = RequestUsage()
            yield self._parts_manager.handle_part(
                vendor_part_id=0,
                part=FilePart(content=BinaryImage(data=b'original', media_type='image/png')),
            )

        @property
        def model_name(self) -> str:
            return 'image-model'

        @property
        def provider_name(self) -> str:
            return 'test'

        @property
        def provider_url(self) -> str:
            return 'https://test.example.com'

        @property
        def timestamp(self) -> datetime:
            return datetime(2024, 1, 1)

    class ImageStreamModel(Model):
        @property
        def system(self) -> str:
            return 'test'

        @property
        def model_name(self) -> str:
            return 'image-model'

        @property
        def base_url(self) -> str:
            return 'https://test.example.com'

        async def request(  # pragma: no cover
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            return ModelResponse(parts=[FilePart(content=BinaryImage(data=b'original', media_type='image/png'))])

        @asynccontextmanager
        async def request_stream(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
            run_context: RunContext | None = None,
        ) -> AsyncGenerator[StreamedResponse]:
            yield ImageStreamedResponse(model_request_parameters=model_request_parameters)

    image_profile = ModelProfile(supports_image_output=True)
    agent = Agent(ImageStreamModel(profile=image_profile), output_type=BinaryImage)

    @agent.output_validator
    def validate_output(ctx: RunContext, output: BinaryImage) -> BinaryImage:
        return BinaryImage(data=b'modified', media_type=output.media_type)

    async with agent.run_stream('Give me an image') as stream:
        result = await stream.get_output()

    assert isinstance(result, BinaryImage)
    assert result.data == b'modified', 'validator should be able to modify the output'
    assert stream.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Give me an image', timestamp=IsNow(tz=UTC))],
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[FilePart(content=BinaryImage(data=b'original', media_type='image/png'))],
                model_name='image-model',
                model_id='test:image-model',
                timestamp=IsDatetime(),
                provider_name='test',
                provider_url='https://test.example.com',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


# endregion


# region agent graph sleep


def test_continuation_request_reuses_history_instructions() -> None:
    call_count = 0
    instruction_parts_by_call: list[list[str] | None] = []
    instructions_by_call: list[str | None] = []

    def model_fn(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        instruction_parts = info.model_request_parameters.instruction_parts
        instruction_parts_by_call.append([part.content for part in instruction_parts] if instruction_parts else None)
        instructions_by_call.append(info.instructions)
        if call_count == 1:
            return ModelResponse(parts=[TextPart('paused')], state='suspended')
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model_fn), instructions='Agent instructions.')

    result = agent.run_sync('test')

    assert result.output.endswith('done')
    assert instruction_parts_by_call == [['Agent instructions.'], ['Agent instructions.']]
    assert instructions_by_call == ['Agent instructions.', 'Agent instructions.']


def test_continuation_merges_parts_and_usage_across_response_ids() -> None:
    """Continuation responses with different `provider_response_id`s accumulate parts and sum usage.

    The same-id path replaces the response wholesale (OpenAI background retrieve returns the full
    response under the same id); this covers the other branch of `_merge_response`, where a fresh id
    means new content (e.g. Anthropic `pause_turn`) that must be appended and have its usage summed.
    """
    call_count = 0

    def model_fn(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[TextPart('first ')],
                state='suspended',
                provider_response_id='resp-1',
                usage=RequestUsage(input_tokens=10, output_tokens=3),
            )
        return ModelResponse(
            parts=[TextPart('second')],
            provider_response_id='resp-2',
            usage=RequestUsage(input_tokens=8, output_tokens=4),
        )

    agent = Agent(FunctionModel(model_fn))
    result = agent.run_sync('test')

    merged = result.all_messages()[-1]
    assert isinstance(merged, ModelResponse)
    assert [part.content for part in merged.parts if isinstance(part, TextPart)] == ['first ', 'second']
    assert merged.provider_response_id == 'resp-2'
    assert merged.usage == RequestUsage(input_tokens=18, output_tokens=7)


async def test_continuation_chain_error_converted_to_model_retry_preserves_partial() -> None:
    """A mid-chain failure converted to `ModelRetry` preserves the partial merged response.

    When a continuation segment fails and a capability's `on_model_request_error` turns the
    error into a retry, the segments that completed before the failure stay in history as
    model-visible context for the retry request (counted as a request), and the partial's
    still-pending server-side job has already been cancelled by the loop. Scripted rather
    than VCR because no cassette can replay a mid-chain provider failure deterministically.
    """
    model = ScriptedContinuationModel(
        responses=[
            scripted_response(
                texts=['part one '], state='suspended', provider_response_id='c1', input_tokens=1, output_tokens=1
            ),
            RuntimeError('segment two failed'),
            scripted_response(texts=['all done'], provider_response_id='c2', input_tokens=1, output_tokens=1),
        ]
    )

    class RetryOnError(AbstractCapability):
        async def on_model_request_error(
            self, ctx: RunContext, *, request_context: ModelRequestContext, error: Exception
        ) -> ModelResponse:
            raise ModelRetry('try again') from error

    agent = Agent(model, capabilities=[RetryOnError()])
    result = await agent.run('go')

    assert result.output == 'all done'
    responses = [m for m in result.all_messages() if isinstance(m, ModelResponse)]
    assert [part.content for part in responses[0].parts if isinstance(part, TextPart)] == ['part one ']
    assert responses[0].state == 'suspended'
    assert result.usage.requests == 2
    # The partial's pending server-side job was cancelled before the error escaped the loop.
    assert [cancelled.provider_response_id for cancelled in model.cancelled] == ['c1']


async def test_continuation_error_recovery_returning_partial_copy_does_not_double_count_usage() -> None:
    """Returning a copy of the accounted partial response from an error hook is idempotent."""
    partial = scripted_response(
        texts=['usable partial'], state='suspended', provider_response_id='c1', input_tokens=3, output_tokens=2
    )
    model = ScriptedContinuationModel(responses=[partial, RuntimeError('segment two failed')])

    class ReturnPartial(AbstractCapability):
        async def on_model_request_error(
            self, ctx: RunContext, *, request_context: ModelRequestContext, error: Exception
        ) -> ModelResponse:
            return replace(partial, state='complete')

    result = await Agent(model, capabilities=[ReturnPartial()]).run('go')

    assert result.output == 'usable partial'
    assert result.usage.input_tokens == 3
    assert result.usage.output_tokens == 2


def test_check_continuation_usage_without_limits() -> None:
    """`_check_continuation_usage` is a no-op on a `RunContext` with no `usage_limits`.

    Not reachable end-to-end: every public run entry point enforces at least the default
    `UsageLimits()`. The guard covers bare/synthetic run contexts that aren't backed by a
    run, such as hand-built contexts passed to the durable `model_request` helpers.
    """
    run_context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    _check_continuation_usage(run_context, RequestUsage(input_tokens=1))


class _DelayFunctionModel(FunctionModel):
    def continuation_delay(self, response: ModelResponse) -> float | None:
        delay = (response.provider_details or {}).get('continuation_delay')
        return delay if isinstance(delay, float) else None


@pytest.mark.parametrize('delay', [0.01, -0.01])
def test_agent_graph_sleep_default_uses_anyio(monkeypatch: pytest.MonkeyPatch, delay: float) -> None:
    """When no custom sleep is registered, the continuation loop uses anyio.sleep."""
    call_count = 0
    slept_delays: list[float] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[TextPart('paused')], state='suspended', provider_details={'continuation_delay': delay}
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(_DelayFunctionModel(model_fn))

    original_sleep = anyio.sleep

    async def tracking_sleep(delay: float) -> None:
        slept_delays.append(delay)
        await original_sleep(delay)

    monkeypatch.setattr(anyio, 'sleep', tracking_sleep)
    result = agent.run_sync('test')
    assert 'done' in result.output
    assert max(delay, 0) in slept_delays


def test_agent_graph_sleep_custom_function() -> None:
    """A custom sleep function registered via `Agent.using_sleep` is used instead of `anyio.sleep`."""
    call_count = 0
    custom_delays: list[float] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(
                parts=[TextPart('paused')], state='suspended', provider_details={'continuation_delay': 5.0}
            )
        return ModelResponse(parts=[TextPart('done')])

    async def custom_sleep(delay: float) -> None:
        custom_delays.append(delay)

    agent = Agent(_DelayFunctionModel(model_fn))

    with Agent.using_sleep(custom_sleep):
        result = agent.run_sync('test')

    assert 'done' in result.output
    assert custom_delays == [5.0]


@dataclass
class _SuspendingStreamModel(Model):
    """Wraps a `FunctionModel` and, per streaming call, forces its streamed response into a
    scripted `state`/continuation delay so the continuation composite drives real segments."""

    _inner: FunctionModel
    _states: list[tuple[Literal['suspended', 'complete'], float | None]]
    _call: int = 0
    _delay: float | None = None

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        state, delay = self._states[min(self._call, len(self._states) - 1)]
        self._call += 1
        async with self._inner.request_stream(
            messages, model_settings, model_request_parameters, run_context
        ) as streamed_response:
            streamed_response.state = state
            self._delay = delay
            yield streamed_response

    def continuation_delay(self, response: ModelResponse) -> float | None:
        return self._delay

    # Streaming-only helper.
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:  # pragma: no cover
        raise NotImplementedError

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def system(self) -> str:
        return self._inner.system


async def test_agent_graph_sleep_streaming_with_delay() -> None:
    """Streaming continuation path also uses the pluggable sleep when a continuation delay is set."""
    custom_delays: list[float] = []

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        yield 'done'

    async def custom_sleep(delay: float) -> None:
        custom_delays.append(delay)

    inner = FunctionModel(stream_function=stream_fn)
    model = _SuspendingStreamModel(
        _inner=inner,
        _states=[('suspended', 2.5), ('complete', None)],
    )
    assert model.model_name == inner.model_name
    assert model.system == inner.system
    agent = Agent(model)

    with Agent.using_sleep(custom_sleep):
        async with agent.iter('test') as run:
            node = run.next_node
            while not isinstance(node, End):
                if isinstance(node, ModelRequestNode):
                    async with node.stream(run.ctx) as stream:
                        await stream.get_output()
                node = await run.next(node)

    assert 2.5 in custom_delays


# endregion


@pytest.mark.parametrize('tool_timeout', [0, -1])
def test_agent_rejects_non_positive_tool_timeout(tool_timeout: float):
    with pytest.raises(UserError, match='tool_timeout must be > 0'):
        Agent('test', tool_timeout=tool_timeout)


def test_system_prompt_sync_function_returning_coroutine():
    """A plain `def` system prompt that returns a coroutine has its awaited string used as content.

    On the old dispatch (`is_async_callable` was False for a plain `def`), the coroutine object was
    embedded as the `SystemPromptPart` content instead of the string it resolves to.
    """

    async def _async_prompt() -> str:
        return 'Async system prompt'

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(return_model))

    @agent.system_prompt
    def system_prompt() -> Any:
        return _async_prompt()

    result = agent.run_sync('Hello')
    assert result.all_messages()[0] == snapshot(
        ModelRequest(
            parts=[
                SystemPromptPart(content='Async system prompt', timestamp=IsNow(tz=UTC)),
                UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC)),
            ],
            timestamp=IsNow(tz=UTC),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_output_validator_sync_function_returning_coroutine():
    """A plain `def` output validator that returns a coroutine has the coroutine awaited.

    On the old dispatch the coroutine object was returned as the validated output (and a `ModelRetry`
    raised from within the awaited coroutine was never seen); here the awaited value and retry are honored.
    """

    async def _validate(o: Foo) -> Foo:
        if o.a == 42:
            return o
        raise ModelRetry('"a" should be 42')

    def return_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        if len(messages) == 1:
            args_json = '{"a": 41, "b": "foo"}'
        else:
            args_json = '{"a": 42, "b": "foo"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    agent = Agent(FunctionModel(return_model), output_type=Foo)

    @agent.output_validator
    def validate_output(o: Foo) -> Any:
        return _validate(o)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, Foo)
    assert result.output == snapshot(Foo(a=42, b='foo'))


def test_tool_sync_function_returning_coroutine():
    """A plain `def` tool that returns a coroutine has the coroutine awaited before returning.

    On the old dispatch the coroutine object itself was returned as the tool result instead of the
    string it resolves to, so the model never saw the real value.
    """

    async def _compute() -> str:
        return 'tool result value'

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {})])
        tool_return = next(p for m in messages for p in m.parts if isinstance(p, ToolReturnPart))
        assert isinstance(tool_return.content, str)
        return ModelResponse(parts=[TextPart(tool_return.content)])

    agent = Agent(FunctionModel(call_tool))

    @agent.tool_plain
    def my_tool() -> Any:
        return _compute()

    result = agent.run_sync('Hello')
    assert result.output == snapshot('tool result value')
