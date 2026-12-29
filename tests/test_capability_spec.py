"""Tests for capability specifications, schemas, construction, and merging.

Split out of `test_capabilities.py` per #7304.
"""

from __future__ import annotations

import builtins
import importlib
import inspect
import json
import pkgutil
import re
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Self, TypeVar, cast, get_args, get_type_hints
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
from pydantic import SecretStr, TypeAdapter

import pydantic_ai.providers
from pydantic_ai import Capability as TopLevelCapability
from pydantic_ai._run_context import RunContext
from pydantic_ai._spec import CapabilitySpec
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.agent import Agent
from pydantic_ai.agent._spec_providers import SPEC_PROVIDERS
from pydantic_ai.agent.spec import (
    AgentSpec,
    _builtin_provider_class,  # pyright: ignore[reportPrivateUsage]
    _package_installed,  # pyright: ignore[reportPrivateUsage]
    _provider_client_types,  # pyright: ignore[reportPrivateUsage]
    _provider_spec_target,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai.capabilities import (
    CAPABILITY_TYPES,
    MCP,
    BatchModelRequests,
    Caching,
    Capability,
    Citations,
    CompactionThreshold,
    FileUnderstanding,
    ImageGeneration,
    IncludeToolReturnSchemas,
    Instrumentation,
    LocalWorkspace,
    ModelFallback,
    ModelFromCredentials,
    ModelInstructions,
    NativeCompaction,
    NativeTool,
    PrefixTools,
    RaiseContentFilterError,
    ReinjectSystemPrompt,
    RetryOnModelErrors,
    SetToolMetadata,
    Thinking,
    ToolSearch,
    WebFetch,
    WebSearch,
    WindowsWorkspace,
    XSearch,
)
from pydantic_ai.capabilities.abstract import AbstractCapability
from pydantic_ai.capabilities.native_tool import NativeTool as NativeToolCap
from pydantic_ai.exceptions import (
    UserError,
)
from pydantic_ai.messages import (
    BinaryImage,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.native_tools import (
    NATIVE_TOOL_TYPES,
    AbstractNativeTool,
    CodeExecutionTool,
    MCPServerTool,
    WebFetchTool,
    WebSearchTool,
)
from pydantic_ai.native_tools._tool_search import ToolSearchTool
from pydantic_ai.providers import Provider
from pydantic_ai.settings import ModelSettings as _ModelSettings, ToolOrOutput

from ._inline_snapshot import snapshot
from .capability_models import (
    CustomCapability,
    ToolsetFuncCapability,
    make_text_response,
    noop_greet as _noop_greet,
    registered_capability_context as _registered_capability_context,
)
from .conftest import iter_message_parts, remove_schema_descriptions, try_import

_SEARCH_TOOLS_NAME = ToolSearch.function_tool_name

pytestmark = []

with try_import() as logfire_imports_successful:
    from logfire.testing import CaptureLogfire

with try_import() as anthropic_imports_successful:
    from pydantic_ai.providers.anthropic import AnthropicProvider  # noqa: F401  # pyright: ignore[reportUnusedImport]

with try_import() as openai_imports_successful:
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel, OpenAIResponsesModelSettings
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

    class MyGatewayProvider(OpenAIProvider):
        """A custom provider whose spec takes a region instead of a base URL."""

        @classmethod
        def from_spec(cls, *, region: str, api_key: SecretStr) -> Self:
            return cls(base_url=f'https://{region}.gateway.example.com/v1', api_key=api_key)

    class KebabNamedProvider(MyGatewayProvider):
        @classmethod
        def get_serialization_name(cls) -> str | None:
            return 'azure'

    class RenamedGatewayProvider(MyGatewayProvider):
        @classmethod
        def get_serialization_name(cls) -> str | None:
            return 'OpenAICompatible'


with try_import() as jsonschema_imports_successful:
    from jsonschema.validators import validator_for


def test_capability_top_level_export() -> None:
    assert TopLevelCapability is Capability


def test_capability_types() -> None:
    assert CAPABILITY_TYPES == snapshot(
        {
            'ModelFromCredentials': ModelFromCredentials,
            'NativeTool': NativeTool,
            'BatchModelRequests': BatchModelRequests,
            'Caching': Caching,
            'Citations': Citations,
            'CompactionThreshold': CompactionThreshold,
            'RaiseContentFilterError': RaiseContentFilterError,
            'FileUnderstanding': FileUnderstanding,
            'ImageGeneration': ImageGeneration,
            'IncludeToolReturnSchemas': IncludeToolReturnSchemas,
            'Instrumentation': Instrumentation,
            'LocalWorkspace': LocalWorkspace,
            'MCP': MCP,
            'ModelFallback': ModelFallback,
            'ModelInstructions': ModelInstructions,
            'NativeCompaction': NativeCompaction,
            'PrefixTools': PrefixTools,
            'ReinjectSystemPrompt': ReinjectSystemPrompt,
            'RetryOnModelErrors': RetryOnModelErrors,
            'SetToolMetadata': SetToolMetadata,
            'Thinking': Thinking,
            'ToolSearch': ToolSearch,
            'WebFetch': WebFetch,
            'WebSearch': WebSearch,
            'WindowsWorkspace': WindowsWorkspace,
            'XSearch': XSearch,
        }
    )


def test_instrumentation_default_settings() -> None:
    """`Instrumentation()` lazy-imports `InstrumentationSettings` and constructs default settings."""
    instr = Instrumentation()
    assert isinstance(instr.settings, InstrumentationSettings)


@pytest.mark.skipif(not logfire_imports_successful(), reason='logfire not installed')
async def test_instrumentation_removes_binary_content_from_nested_lists(
    allow_model_requests: None, capfire: CaptureLogfire
):
    def image_list() -> list[BinaryImage]:
        return [BinaryImage(data=b'secret', media_type='image/png')]

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='image_list', args={})])

    agent = Agent(
        FunctionModel(model_fn),
        tools=[image_list],
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=False))],
    )
    await agent.run('Generate images')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    tool_span = next(span for span in spans if span['name'] == 'execute_tool image_list')
    assert tool_span['attributes']['gen_ai.tool.call.result'] == snapshot(
        [{'type': 'blob', 'mime_type': 'image/png', 'modality': 'image'}]
    )


def test_instrumentation_spec_covers_every_serializable_setting() -> None:
    """A spec can set every `InstrumentationSettings` option that survives YAML.

    `from_spec` names its parameters rather than forwarding `**kwargs`, which is worth keeping --
    it types the surface and generates the JSON schema. The cost is that an option left out of the
    signature stops being expressible, so this asserts the signature against the settings class
    instead of against a hand-written list that can drift from it.
    """
    import inspect

    from pydantic_ai.models.instrumented import InstrumentationSettings

    # `tracer_provider` and `meter_provider` are live OTel objects, so they cannot come from YAML.
    serializable = {
        name
        for name in inspect.signature(InstrumentationSettings.__init__).parameters
        if name not in {'self', 'tracer_provider', 'meter_provider'}
    }
    accepted = set(inspect.signature(Instrumentation.from_spec).parameters)

    assert not (serializable - accepted), (
        f'`Instrumentation.from_spec` cannot express {sorted(serializable - accepted)}, '
        'so a spec that sets it now raises `TypeError`.'
    )
    assert (
        Instrumentation.from_spec(include_model_request_parameters=False).settings.include_model_request_parameters
        is False
    )
    assert Instrumentation.from_spec(span_metadata_keys=['tenant']).settings.span_metadata_keys == ('tenant',)


def test_instrumentation_spec_will_not_name_the_capability() -> None:
    """An agent has one instrumentation configuration, so a spec has nothing to name.

    `id` is a constructor argument, but exposing it through a spec would invite two
    `Instrumentation` capabilities that no longer share an id -- and so no longer resolve to one,
    which is the whole point of the class declaring a default.
    """
    with pytest.raises(TypeError, match='id'):
        Instrumentation.from_spec(id='monitoring')  # pyright: ignore[reportCallIssue]

    assert Instrumentation.from_spec().id == 'instrumentation'


def test_agent_from_spec_basic():
    """Test Agent.from_spec with basic capabilities."""
    agent = Agent.from_spec(
        {
            'model': 'test',
            'instructions': 'You are a helpful agent.',
            'model_settings': {'max_tokens': 4096},
            'capabilities': [
                {'WebSearch': {'local': 'duckduckgo'}},
            ],
        }
    )
    assert agent.model is not None


@pytest.mark.parametrize('via', ['from_spec', 'from_file'])
def test_agent_from_spec_constructs_subclass(tmp_path: Path, via: str) -> None:
    """A subclass is constructed through its own `__init__`, so the defaults it adds there apply."""

    class DefaultedAgent(Agent):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs['capabilities'] = [*(kwargs.get('capabilities') or ()), TopLevelCapability(instructions='Default.')]
            super().__init__(*args, **kwargs)

    if via == 'from_file':
        path = tmp_path / 'agent.json'
        path.write_text('{"model": "test"}')
        agent = DefaultedAgent.from_file(path)
    else:
        agent = DefaultedAgent.from_spec({'model': 'test'})

    assert type(agent) is DefaultedAgent
    result = agent.run_sync('Hello')
    request = result.all_messages()[0]
    assert isinstance(request, ModelRequest)
    assert request.instructions == 'Default.'


def test_agent_from_spec_no_capabilities():
    """Test Agent.from_spec with no capabilities."""
    agent = Agent.from_spec({'model': 'test'})
    assert isinstance(agent.model, TestModel)


def test_agent_from_spec_image_generation():
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [{'ImageGeneration': {'local': False}}],
        }
    )
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    cap = next(c for c in children if isinstance(c, ImageGeneration))
    assert cap.local is False


def test_agent_from_spec_deprecated_fallback_model_key():
    """A spec written against the old key keeps loading, and warns at the loading line.

    The deprecated name stays in `ImageGeneration.__init__` and `XSearch.__init__` for exactly
    this: the published schema forbids extra keys, so removing it would fail such a spec outright
    rather than deprecate it. `from_spec` reaches the capability through several pydantic-ai
    frames, so the notice has to be attributed past them to be filterable by the user's module.
    """
    with pytest.warns(
        PydanticAIDeprecationWarning, match=r'`fallback_model` is deprecated; use `fallback_subagent_model`'
    ) as record:
        agent = Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [
                    {'ImageGeneration': {'fallback_model': 'openai-responses:gpt-5.4'}},
                    {'XSearch': {'fallback_model': 'xai:grok-4.3'}},
                ],
            }
        )
    assert [warning.filename for warning in record] == [__file__, __file__]
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    image_gen = next(c for c in children if isinstance(c, ImageGeneration))
    x_search = next(c for c in children if isinstance(c, XSearch))
    assert image_gen.fallback_subagent_model == 'openai-responses:gpt-5.4'
    assert x_search.fallback_subagent_model == 'xai:grok-4.3'


def test_agent_from_spec_fallback_subagent_model_key():
    """The current key configures the same subagent from a spec."""
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {'ImageGeneration': {'fallback_subagent_model': 'openai-responses:gpt-5.4'}},
                {'XSearch': {'fallback_subagent_model': 'xai:grok-4.3'}},
            ],
        }
    )
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    image_gen = next(c for c in children if isinstance(c, ImageGeneration))
    x_search = next(c for c in children if isinstance(c, XSearch))
    assert image_gen.fallback_subagent_model == 'openai-responses:gpt-5.4'
    assert x_search.fallback_subagent_model == 'xai:grok-4.3'
    assert image_gen.get_toolset() is not None
    assert x_search.get_toolset() is not None


@pytest.mark.parametrize('name, model', [('ImageGeneration', 'openai-responses:gpt-5.4'), ('XSearch', 'xai:grok-4.3')])
def test_agent_from_spec_rejects_both_fallback_model_keys(name: str, model: str):
    """A spec carrying both spellings is refused rather than silently picking one.

    `_spec.load_from_registry` wraps every capability-constructor error, so the refusal the
    constructor raises as a `UserError` reaches the caller as a `ValueError` naming the capability,
    with the `UserError` as its cause. Direct construction raises the `UserError` itself, which
    `tests/test_capability_image_generation.py` and `tests/test_capability_native_or_local.py` pin.
    """
    with pytest.raises(ValueError, match=f'Failed to instantiate capability {name!r}') as exc_info:
        Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [{name: {'fallback_model': model, 'fallback_subagent_model': model}}],
            }
        )
    cause = exc_info.value.__cause__
    assert isinstance(cause, UserError)
    assert str(cause).startswith(f'{name}: cannot specify both `fallback_model` and `fallback_subagent_model`')


def test_agent_from_spec_direct_image_generation():
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {
                    'ImageGeneration': {
                        'native': False,
                        'fallback_image_model': 'openai:gpt-image-1.5',
                        'dimensions': [1280, 720],
                    }
                }
            ],
        }
    )
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    cap = next(c for c in children if isinstance(c, ImageGeneration))
    assert cap.dimensions == (1280, 720)
    assert isinstance(cap.dimensions, tuple)
    assert cap.get_toolset() is not None


def test_image_generation_from_spec_takes_dimensions_as_a_list():
    """Called directly rather than through a spec, which validates `dimensions` into a tuple, it takes a list too."""
    cap = ImageGeneration[None].from_spec(
        native=False,
        fallback_image_model='openai:gpt-image-1.5',
        dimensions=[1280, 720],  # pyright: ignore[reportArgumentType]
    )
    assert cap.dimensions == (1280, 720)


def test_agent_from_spec_rejects_invalid_image_dimensions_length():
    with pytest.raises(ValueError, match='`dimensions` must contain exactly two integers'):
        Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [{'ImageGeneration': {'local': False, 'dimensions': [1280]}}],
            }
        )


def test_agent_from_spec_web_fetch():
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [{'WebFetch': {'allowed_domains': ['example.com'], 'max_uses': 5, 'local': True}}],
        }
    )
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    cap = next(c for c in children if isinstance(c, WebFetch))
    assert cap.allowed_domains == ['example.com']
    assert cap.max_uses == 5


def test_agent_from_spec_batch_model_requests(tmp_path: Path):
    """A spec gives durations as seconds or ISO 8601 durations, and each agent built from it has its own pool."""
    spec_path = tmp_path / 'agent.yaml'
    spec_path.write_text(
        'model: test\n'
        'capabilities:\n'
        '  - BatchModelRequests:\n'
        '      max_requests: 5000\n'
        '      max_wait: PT5M\n'
        '      max_resubmissions: 0\n'
        '      poll_interval: 1.5\n'
        '      max_poll_interval: "00:20:00"\n',
        encoding='utf-8',
    )
    spec = AgentSpec.from_file(spec_path)

    def batching(agent: Agent[Any, Any]) -> BatchModelRequests:
        children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
        return next(c for c in children if isinstance(c, BatchModelRequests))

    first = batching(Agent.from_spec(spec))
    assert first == BatchModelRequests(
        max_requests=5000,
        max_wait=timedelta(minutes=5),
        max_resubmissions=0,
        poll_interval=timedelta(seconds=1.5),
        max_poll_interval=timedelta(minutes=20),
    )
    second = batching(Agent.from_spec(spec))
    assert second is not first
    assert second._pool is not first._pool  # pyright: ignore[reportPrivateUsage]

    defaults = batching(Agent.from_spec({'model': 'test', 'capabilities': ['BatchModelRequests']}))
    assert defaults == BatchModelRequests()
    no_wait = batching(Agent.from_spec({'model': 'test', 'capabilities': [{'BatchModelRequests': {'max_wait': None}}]}))
    assert no_wait.max_wait is None


async def test_agent_from_spec_batch_model_requests_runs_in_a_batch():
    agent = Agent.from_spec(
        {'model': 'test', 'capabilities': [{'BatchModelRequests': {'max_wait': 0.001, 'poll_interval': 0.001}}]}
    )
    result = await agent.run('Hello')
    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    assert result.output == 'success (no tool calls)'
    assert 'batch' in (response.provider_details or {})


def test_agent_from_spec_mcp():
    pytest.importorskip('mcp', reason='mcp package not installed')
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {
                    'MCP': {
                        'url': 'https://mcp.example.com/sse',
                        'allowed_tools': ['search'],
                        'tool_prefix': True,
                        'native': True,
                        'id': 'search-mcp',
                        'description': 'Search MCP server.',
                        'include_instructions': False,
                        'defer_loading': True,
                    }
                }
            ],
        }
    )
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    cap = next(c for c in children if isinstance(c, MCP))
    assert cap.url == 'https://mcp.example.com/sse'
    assert cap.allowed_tools == ['search']
    assert cap.tool_prefix is True
    assert cap.id == 'search-mcp'
    assert cap.description == 'Search MCP server.'
    assert cap.include_instructions is False
    assert cap.defer_loading is True


@pytest.mark.parametrize('url', ['./server.py', 'server.js', '/opt/mcp/server', 'server'])
def test_agent_from_spec_mcp_url_must_be_http_url(url: str):
    """A spec's `MCP` `url` that isn't an `http(s)://` URL is refused, as a string `local=` is, so it can't start a local server."""
    with pytest.raises(ValueError, match=rf"MCP\(url='{re.escape(url)}'\) must be an `http\(s\)://` URL"):
        Agent.from_spec({'model': 'test', 'capabilities': [{'MCP': {'url': url}}]})


def test_agent_from_spec_unknown_capability():
    """Test Agent.from_spec with an unknown capability name."""
    with pytest.raises(ValueError, match="Capability 'Unknown' is not in the provided"):
        Agent.from_spec(
            {
                'model': 'test',
                'capabilities': ['Unknown'],
            }
        )


def test_agent_from_spec_bad_args():
    """Test Agent.from_spec with bad arguments for a capability."""
    with pytest.raises(ValueError, match="Failed to instantiate capability 'WebSearch'"):
        Agent.from_spec(
            {
                'model': 'test',
                'capabilities': [
                    {'WebSearch': {'nonexistent_param': 'value'}},
                ],
            }
        )


@dataclass
class CapabilityWithCallbackParam(AbstractCapability):
    """Custom capability with a mix of serializable and non-serializable params."""

    max_retries: int = 3
    on_error: Callable[..., Any] = lambda: None  # purely Callable, filtered from schema
    verbose: Callable[..., Any] | bool = False  # Callable | bool, only bool survives in schema
    hooks: Callable[..., Any] | Callable[..., None] = lambda: None  # union of all non-serializable, entirely filtered


def test_agent_from_spec_custom_capability():
    """Test Agent.from_spec with a custom capability type."""
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {'CustomCapability': 'world'},
            ],
        },
        custom_capability_types=[CustomCapability],
    )
    assert agent.model is not None


def test_agent_from_spec_with_agent_spec_object():
    """Test Agent.from_spec with an AgentSpec instance."""
    spec = AgentSpec(
        model='test',
        instructions='You are helpful.',
        capabilities=[
            CapabilitySpec(name='WebSearch', arguments={'local': 'duckduckgo'}),
        ],
    )
    agent = Agent.from_spec(spec)
    assert agent.model is not None


def test_agent_from_spec_output_type():
    """Test Agent.from_spec with output_type parameter."""
    from pydantic import BaseModel

    class MyOutput(BaseModel):
        name: str
        value: int

    agent = Agent.from_spec({'model': 'test'}, output_type=MyOutput)
    assert agent.output_type == MyOutput


def test_agent_from_spec_output_schema():
    """Test Agent.from_spec with output_schema in spec."""
    schema = {
        'type': 'object',
        'properties': {
            'name': {'type': 'string'},
            'age': {'type': 'integer'},
        },
        'required': ['name', 'age'],
    }
    agent = Agent.from_spec({'model': 'test', 'output_schema': schema})
    # output_type should be a StructuredDict subclass (dict subclass with JSON schema)
    assert agent.output_type is not str
    assert isinstance(agent.output_type, type) and issubclass(agent.output_type, dict)


def test_agent_from_spec_output_type_takes_precedence():
    """Test that output_type parameter takes precedence over output_schema in spec."""
    from pydantic import BaseModel

    class MyOutput(BaseModel):
        name: str

    schema = {
        'type': 'object',
        'properties': {'name': {'type': 'string'}},
        'required': ['name'],
    }
    agent = Agent.from_spec({'model': 'test', 'output_schema': schema}, output_type=MyOutput)
    assert agent.output_type == MyOutput


def test_agent_from_spec_output_schema_invalid():
    """Test Agent.from_spec with a non-object output_schema raises UserError."""
    with pytest.raises(UserError, match='Schema must be an object'):
        Agent.from_spec({'model': 'test', 'output_schema': {'type': 'string'}})


async def test_agent_from_spec_output_schema_integration():
    """Test Agent.from_spec with output_schema produces dict output."""
    schema = {
        'type': 'object',
        'properties': {
            'city': {'type': 'string'},
            'country': {'type': 'string'},
        },
        'required': ['city', 'country'],
    }
    agent = Agent.from_spec({'model': 'test', 'output_schema': schema})
    result = await agent.run(
        'Tell me a city',
        model=TestModel(custom_output_args={'city': 'Paris', 'country': 'France'}),
    )
    assert result.output == {'city': 'Paris', 'country': 'France'}


def test_agent_from_spec_name():
    agent = Agent.from_spec({'model': 'test', 'name': 'my-agent'})
    assert agent.name == 'my-agent'


def test_agent_from_spec_name_override():
    agent = Agent.from_spec({'model': 'test', 'name': 'spec-name'}, name='override-name')
    assert agent.name == 'override-name'


def test_agent_from_spec_description():
    agent = Agent.from_spec({'model': 'test', 'description': 'A helpful agent'})
    assert agent.description == 'A helpful agent'


def test_agent_from_spec_description_override():
    agent = Agent.from_spec({'model': 'test', 'description': 'spec-desc'}, description='override-desc')
    assert agent.description == 'override-desc'


def test_agent_from_spec_instructions():
    agent = Agent.from_spec({'model': 'test', 'instructions': 'Be helpful.'})
    assert 'Be helpful.' in [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_instructions_list():
    agent = Agent.from_spec({'model': 'test', 'instructions': ['First.', 'Second.']})
    assert 'First.' in [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]
    assert 'Second.' in [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_instructions_merged():
    agent = Agent.from_spec(
        {'model': 'test', 'instructions': 'From spec.'},
        instructions='From arg.',
    )
    assert 'From spec.' in [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]
    assert 'From arg.' in [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_model_settings():
    agent = Agent.from_spec({'model': 'test', 'model_settings': {'temperature': 0.5, 'max_tokens': 100}})
    ms = agent.model_settings
    assert isinstance(ms, dict)
    assert ms.get('temperature') == 0.5  # pyright: ignore[reportUnknownMemberType]
    assert ms.get('max_tokens') == 100  # pyright: ignore[reportUnknownMemberType]


def test_agent_from_spec_model_settings_merged():
    agent = Agent.from_spec(
        {'model': 'test', 'model_settings': {'temperature': 0.5, 'max_tokens': 100}},
        model_settings={'temperature': 0.9},
    )
    ms = agent.model_settings
    assert isinstance(ms, dict)
    assert ms.get('temperature') == 0.9  # pyright: ignore[reportUnknownMemberType]
    assert ms.get('max_tokens') == 100  # pyright: ignore[reportUnknownMemberType]


def test_agent_from_spec_retries():
    agent = Agent.from_spec({'model': 'test', 'retries': 5})
    assert agent._max_tool_retries == 5  # pyright: ignore[reportPrivateUsage]
    assert agent._max_output_retries == 5  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_retries_dict():
    agent = Agent.from_spec({'model': 'test', 'retries': {'tools': 2, 'output': 4}})
    assert agent._max_tool_retries == 2  # pyright: ignore[reportPrivateUsage]
    assert agent._max_output_retries == 4  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_retries_override():
    agent = Agent.from_spec({'model': 'test', 'retries': 5}, retries=2)
    assert agent._max_tool_retries == 2  # pyright: ignore[reportPrivateUsage]
    assert agent._max_output_retries == 2  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_no_retries_does_not_warn():
    """`from_spec` without an explicit retry budget uses the default budgets."""
    agent = Agent.from_spec({'model': 'test'})

    assert agent._max_tool_retries == 1  # pyright: ignore[reportPrivateUsage]
    assert agent._max_output_retries == 1  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_explicit_retries_does_not_warn():
    """`AgentSpec.retries` is canonical."""
    agent = Agent.from_spec({'model': 'test', 'retries': 5})
    assert agent._max_tool_retries == 5  # pyright: ignore[reportPrivateUsage]
    assert agent._max_output_retries == 5  # pyright: ignore[reportPrivateUsage]


def test_agent_spec_retries_field():
    """`AgentSpec.retries` is the canonical field."""
    spec = AgentSpec(model='test', retries=5)
    assert spec.retries == 5


def test_agent_from_spec_end_strategy():
    agent = Agent.from_spec({'model': 'test', 'end_strategy': 'exhaustive'})
    assert agent.end_strategy == 'exhaustive'


def test_agent_from_spec_end_strategy_override():
    agent = Agent.from_spec({'model': 'test', 'end_strategy': 'exhaustive'}, end_strategy='early')
    assert agent.end_strategy == 'early'


def test_agent_from_spec_tool_timeout():
    agent = Agent.from_spec({'model': 'test', 'tool_timeout': 30.0})
    assert agent._tool_timeout == 30.0  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_tool_timeout_override():
    agent = Agent.from_spec({'model': 'test', 'tool_timeout': 30.0}, tool_timeout=5.0)
    assert agent._tool_timeout == 5.0  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_metadata():
    agent = Agent.from_spec({'model': 'test', 'metadata': {'env': 'prod', 'version': '1.0'}})
    assert agent._metadata == {'env': 'prod', 'version': '1.0'}  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_metadata_override():
    agent = Agent.from_spec(
        {'model': 'test', 'metadata': {'env': 'prod'}},
        metadata={'env': 'staging'},
    )
    assert agent._metadata == {'env': 'staging'}  # pyright: ignore[reportPrivateUsage]


def test_agent_from_spec_model_override():
    model = TestModel(model_name='override')
    agent = Agent.from_spec({'model': 'test'}, model=model)
    assert agent.model is model


def _model_spec(provider: dict[str, Any] | str, name: str = 'openai-chat:qwen/qwen3') -> dict[str, Any]:
    return {'model': {'name': name, 'provider': provider}}


_GATEWAY_PROVIDER = {'name': 'my-gateway', 'base_url': 'https://gateway.example.com/v1'}


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('key', ['OpenAICompatible', 'openai-compatible'])
def test_agent_from_spec_model_with_provider(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    """The model name picks the model class, and the provider's secret argument comes from its env var."""
    # Unit (not VCR): building the model from a spec sends no request.
    monkeypatch.setenv('MY_GATEWAY_API_KEY', 'gateway-key')

    agent = Agent.from_spec(_model_spec({key: {**_GATEWAY_PROVIDER, 'api_key': {'env': 'MY_GATEWAY_API_KEY'}}}))

    model = agent.model
    assert isinstance(model, OpenAIChatModel)
    assert model.model_name == 'qwen/qwen3'
    assert model.system == 'my-gateway'
    provider = model._provider  # pyright: ignore[reportPrivateUsage]
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.base_url == 'https://gateway.example.com/v1/'
    assert provider.client.api_key == 'gateway-key'


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_agent_from_spec_model_with_provider_without_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """A secret argument can be `null`, and `OPENAI_API_KEY` isn't sent to an OpenAI-compatible service."""
    # Unit (not VCR): this only builds the model, which sends no request.
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-key')

    agent = Agent.from_spec(_model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'api_key': None}}))

    assert isinstance(agent.model, OpenAIChatModel)
    assert agent.model.client.api_key == 'api-key-not-set'


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize(
    'provider, name, provider_class, model_class, base_url',
    [
        (
            {'OpenAI': {'base_url': 'https://proxy.example.com/v1'}},
            'openai:gpt-5.2',
            lambda: OpenAIProvider,
            lambda: OpenAIResponsesModel,
            'https://proxy.example.com/v1/',
        ),
        (
            {'openai-chat': {'base_url': 'https://proxy.example.com/v1'}},
            'openai-chat:gpt-5.2',
            lambda: OpenAIProvider,
            lambda: OpenAIChatModel,
            'https://proxy.example.com/v1/',
        ),
        (
            {'Azure': {'azure_endpoint': 'https://my.openai.azure.com'}},
            'azure:gpt-5.2',
            lambda: AzureProvider,
            lambda: OpenAIChatModel,
            'https://my.openai.azure.com/openai/',
        ),
        (
            {'azure': {'azure_endpoint': 'https://my.openai.azure.com'}},
            'openai-responses:gpt-5.2',
            lambda: AzureProvider,
            lambda: OpenAIResponsesModel,
            'https://my.openai.azure.com/openai/',
        ),
    ],
    ids=['OpenAI-responses', 'openai-chat', 'Azure-chat', 'azure-responses'],
)
def test_agent_from_spec_model_with_provider_name(
    monkeypatch: pytest.MonkeyPatch,
    provider: dict[str, Any],
    name: str,
    provider_class: Callable[[], type[Provider[Any]]],
    model_class: Callable[[], type[Model]],
    base_url: str,
) -> None:
    """Class-style and provider names both build the provider class, with the spec's arguments."""
    # Unit (not VCR): this only builds the model, which sends no request.
    monkeypatch.setenv('OPENAI_API_KEY', 'openai-key')
    monkeypatch.setenv('AZURE_OPENAI_API_KEY', 'azure-key')
    monkeypatch.setenv('OPENAI_API_VERSION', '2024-12-01-preview')

    agent = Agent.from_spec(_model_spec(provider, name))

    model = agent.model
    assert isinstance(model, OpenAIChatModel | OpenAIResponsesModel)
    assert isinstance(model, model_class())
    assert isinstance(model._provider, provider_class())  # pyright: ignore[reportPrivateUsage]
    assert model._provider.base_url == base_url  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_agent_from_spec_model_with_gateway_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `gateway/<upstream>` provider name builds what `gateway_provider` builds for that upstream."""
    # Unit (not VCR): this only builds the model, which sends no request.
    monkeypatch.setenv('MY_GATEWAY_API_KEY', 'gateway-key')

    agent = Agent.from_spec(
        _model_spec(
            {'gateway/openai': {'api_key': {'env': 'MY_GATEWAY_API_KEY'}, 'base_url': 'https://gateway.example.com'}},
            'gateway/openai:gpt-5.2',
        )
    )

    assert isinstance(agent.model, OpenAIResponsesModel)
    assert agent.model.system == 'openai'
    assert agent.model._provider.base_url == snapshot('https://gateway.example.com/openai/')  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('via', ['from_spec', 'from_file'])
def test_agent_from_spec_model_with_custom_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, via: str) -> None:
    """A custom provider class is found by its class-style name, with the arguments of its `from_spec`."""
    # Unit (not VCR): this only builds the model, which sends no request.
    monkeypatch.setenv('MY_GATEWAY_API_KEY', 'gateway-key')
    spec = AgentSpec.model_validate(
        _model_spec({'MyGateway': {'region': 'eu', 'api_key': {'env': 'MY_GATEWAY_API_KEY'}}})
    )

    if via == 'from_file':
        spec.to_file(tmp_path / 'agent.yaml', custom_provider_types=[MyGatewayProvider])
        agent = Agent.from_file(tmp_path / 'agent.yaml', custom_provider_types=[MyGatewayProvider])
    else:
        agent = Agent.from_spec(spec, custom_provider_types=[MyGatewayProvider])

    assert isinstance(agent.model, OpenAIChatModel)
    provider = agent.model._provider  # pyright: ignore[reportPrivateUsage]
    assert isinstance(provider, MyGatewayProvider)
    assert provider.base_url == 'https://eu.gateway.example.com/v1/'
    assert provider.client.api_key == 'gateway-key'


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize(
    'model_spec, message',
    [
        (
            _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'api_key': 'sk-inline'}}),
            "Argument 'api_key' of provider 'OpenAICompatible' is a secret, so a spec can only reference an environment variable for it, as `{env: VAR_NAME}`.",
        ),
        (
            _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'api_key': {'env': 'MY_UNSET_API_KEY'}}}),
            "The environment variable 'MY_UNSET_API_KEY' referenced by argument 'api_key' of provider 'OpenAICompatible' is not set or empty.",
        ),
        (
            _model_spec({'OpenAICompatible': {'name': 'my-gateway', 'base_url': {'env': 'MY_GATEWAY_BASE_URL'}}}),
            "Argument 'base_url' of provider 'OpenAICompatible' is not a secret, so it cannot be read from an environment variable.",
        ),
        (
            _model_spec({'OpenAICompatible': 'my-gateway'}),
            "The arguments of provider 'OpenAICompatible' in a spec must be given by name, as an object.",
        ),
        (
            _model_spec({'OpenAICompatible': _GATEWAY_PROVIDER}, 'qwen3'),
            "A model spec `name` must have the form `<provider>:<model>`, got 'qwen3'.",
        ),
        (_model_spec({'OpenAICompatible': _GATEWAY_PROVIDER}, 'unknown:qwen3'), 'Unknown model: unknown:qwen3'),
        (
            _model_spec({'OpenAICompatible': _GATEWAY_PROVIDER}, 'sentence-transformers:all-MiniLM-L6-v2'),
            'Unknown model: sentence-transformers:all-MiniLM-L6-v2',
        ),
        (
            _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'apikey': {'env': 'MY_UNSET_API_KEY'}}}),
            "Invalid arguments for provider 'OpenAICompatible': 1 validation error for ProviderArguments\napikey\n  Extra inputs are not permitted",
        ),
        (
            _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'openai_client': 'not-a-client'}}),
            "Invalid arguments for provider 'OpenAICompatible': 1 validation error for ProviderArguments\nopenai_client\n  Extra inputs are not permitted",
        ),
    ],
)
def test_agent_from_spec_model_with_provider_errors(
    monkeypatch: pytest.MonkeyPatch, model_spec: dict[str, Any], message: str
) -> None:
    # Unit (not VCR): every case fails while the model is built, before any request.
    monkeypatch.setenv('MY_UNSET_API_KEY', '')

    with pytest.raises(UserError, match=re.escape(message)):
        Agent.from_spec(model_spec)


@pytest.mark.skipif(
    not openai_imports_successful() or not anthropic_imports_successful(), reason='openai or anthropic not installed'
)
def test_agent_from_spec_model_with_provider_for_another_model_class() -> None:
    """The provider name only picks the provider, so a model class that can't use it raises an error naming both."""
    # Unit (not VCR): building the model fails before any request.
    with pytest.raises(UserError) as exc_info:
        Agent.from_spec(_model_spec({'OpenAICompatible': _GATEWAY_PROVIDER}, 'anthropic:claude-sonnet-4-6'))

    assert str(exc_info.value) == snapshot(
        "Provider 'OpenAICompatible' (OpenAICompatibleProvider) cannot be used with model 'anthropic:claude-sonnet-4-6', which needs a provider like `AnthropicProvider`."
    )


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_agent_from_spec_model_with_unknown_provider() -> None:
    # Unit (not VCR): the provider name is rejected while the spec is loaded.
    with pytest.raises(UserError) as exc_info:
        Agent.from_spec(_model_spec('MyGateway'))

    assert str(exc_info.value).startswith(
        "Provider 'MyGateway' is not a built-in provider or in the provided `custom_provider_types`. Valid choices: ['OpenAI', "
    )


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_agent_from_spec_model_with_codex_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A spec can't hold OAuth credentials, so `OpenAICodex` reads the Codex CLI's `auth.json`."""
    # Unit (not VCR): reading the Codex CLI credentials fails before any request.
    monkeypatch.setenv('CODEX_HOME', str(tmp_path))

    with pytest.raises(UserError, match='No Codex CLI credentials found'):
        Agent.from_spec(_model_spec('OpenAICodex', 'openai-codex:gpt-5.2-codex'))


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize(
    'provider_class, message',
    [
        (lambda: TestModel, 'All custom provider classes must be subclasses of Provider'),
        (
            # Looked up when the test runs: the class only exists when `openai` is installed.
            lambda: KebabNamedProvider,
            "Custom provider class KebabNamedProvider has the name 'azure', which is a provider name.",
        ),
    ],
)
def test_custom_provider_types_validation(provider_class: Callable[[], type[Any]], message: str) -> None:
    """A custom provider class must be a `Provider` with a class-style name."""
    # Unit (not VCR): `from_spec` rejects the custom provider types before any model exists.
    with pytest.raises(ValueError, match=re.escape(message)):
        Agent.from_spec(_model_spec('Azure'), custom_provider_types=[provider_class()])


def test_agent_from_spec_model_override_skips_model_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `model` passed to `from_spec` replaces the spec's model without building it or reading its env vars."""
    # Unit (not VCR): this checks that the spec's model isn't built, so no request is sent.
    agent = Agent.from_spec(
        _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'api_key': {'env': 'MY_UNSET_API_KEY'}}}),
        model=TestModel(model_name='override'),
    )

    assert isinstance(agent.model, TestModel)


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
@pytest.mark.parametrize('via', ['run', 'override'])
async def test_run_time_spec_model_with_provider(via: str) -> None:
    """A model spec in a run-time spec is built too."""
    # Unit (not VCR): the run is entered but never steps, so the model is built and checked without a request.
    agent = Agent('test')
    spec = _model_spec({'OpenAICompatible': _GATEWAY_PROVIDER})

    with agent.override(spec=spec) if via == 'override' else nullcontext():
        async with agent.iter('hello', spec=spec if via == 'run' else None) as run:
            model = run.ctx.deps.model
            assert isinstance(model, OpenAIChatModel)
            assert model.system == 'my-gateway'
            http_client = model._provider._own_http_client  # pyright: ignore[reportPrivateUsage]
            assert http_client is not None and not http_client.is_closed

    # A model built for a single run is closed when the run ends, like one it builds from a model name.
    assert http_client.is_closed == (via == 'run')


@pytest.mark.parametrize('via', ['run', 'override', 'override-around-run'])
async def test_run_time_model_skips_model_spec(via: str) -> None:
    """A `model` passed alongside a run-time spec, or overridden around it, replaces the spec's model without building it."""
    # Unit (not VCR): the runs use `TestModel`, which sends no request.
    agent = Agent('test')
    spec = _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'api_key': {'env': 'MY_UNSET_API_KEY'}}})
    model = TestModel(custom_output_text='explicit model')

    if via == 'override':
        with agent.override(model=model, spec=spec):
            result = await agent.run('hello')
    elif via == 'override-around-run':
        with agent.override(model=model):
            result = await agent.run('hello', spec=spec)
    else:
        result = await agent.run('hello', model=model, spec=spec)

    assert result.output == 'explicit model'


@pytest.mark.parametrize(
    'fmt, expected',
    [
        (
            'yaml',
            snapshot("""\
# yaml-language-server: $schema=agent_schema.json
model:
  name: openai-chat:qwen/qwen3
  provider:
    OpenAICompatible:
      name: my-gateway
      base_url: https://gateway.example.com/v1
      api_key:
        env: MY_GATEWAY_API_KEY
"""),
        ),
        (
            'json',
            snapshot("""\
{
  "$schema": "agent_schema.json",
  "model": {
    "name": "openai-chat:qwen/qwen3",
    "provider": {
      "OpenAICompatible": {
        "name": "my-gateway",
        "base_url": "https://gateway.example.com/v1",
        "api_key": {
          "env": "MY_GATEWAY_API_KEY"
        }
      }
    }
  }
}
"""),
        ),
    ],
)
def test_to_file_roundtrip_model_spec(tmp_path: Path, fmt: str, expected: str) -> None:
    # Unit (not VCR): a spec written to a file and read back, with no model built.
    spec = AgentSpec.model_validate(
        _model_spec({'OpenAICompatible': {**_GATEWAY_PROVIDER, 'api_key': {'env': 'MY_GATEWAY_API_KEY'}}})
    )
    spec_path = tmp_path / f'agent.{fmt}'
    spec.to_file(spec_path)

    assert spec_path.read_text(encoding='utf-8') == expected
    assert AgentSpec.from_file(spec_path).model == spec.model


def _provider_argument_defs(schema: dict[str, Any]) -> dict[str, str]:
    """The name of the arguments definition for each provider name that takes arguments in an agent spec schema."""
    return {
        name: prop['$ref'].removeprefix('#/$defs/')
        for item in schema['$defs']['ModelSpec']['properties']['provider']['anyOf']
        if 'properties' in item
        for name, prop in item['properties'].items()
    }


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_custom_provider_takes_over_class_style_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom provider can take a built-in class-style name, while provider names keep their built-in class."""
    # Unit (not VCR): this builds the schema and the model, which sends no request.
    monkeypatch.setenv('MY_GATEWAY_API_KEY', 'gateway-key')

    schema = AgentSpec.model_json_schema_with_capabilities(custom_provider_types=[RenamedGatewayProvider])
    agent = Agent.from_spec(
        _model_spec({'OpenAICompatible': {'region': 'eu', 'api_key': {'env': 'MY_GATEWAY_API_KEY'}}}),
        custom_provider_types=[RenamedGatewayProvider],
    )

    assert {
        name: _provider_argument_defs(schema)[name] for name in ['OpenAICompatible', 'openai-compatible']
    } == snapshot(
        {'OpenAICompatible': 'RenamedGatewayProviderSpec', 'openai-compatible': 'OpenAICompatibleProviderSpec'}
    )
    assert isinstance(agent.model, OpenAIChatModel)
    assert isinstance(agent.model._provider, RenamedGatewayProvider)  # pyright: ignore[reportPrivateUsage]


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_model_spec_json_schema() -> None:
    """Every provider name is a key in the schema, sharing one definition of arguments per provider class."""
    # Unit (not VCR): the schema is generated from the provider classes, not from any API response.
    schema = AgentSpec.model_json_schema_with_capabilities(custom_provider_types=[MyGatewayProvider])
    defs = schema['$defs']
    provider_items = defs['ModelSpec']['properties']['provider']['anyOf']
    names_without_arguments = {item['const'] for item in provider_items if 'const' in item}
    names_with_arguments = _provider_argument_defs(schema)

    assert {
        name: names_with_arguments[name]
        for name in [
            'OpenAICompatible',
            'openai-compatible',
            'Azure',
            'azure',
            'azure-responses',
            'MyGateway',
            'gateway/chat',
        ]
    } == snapshot(
        {
            'OpenAICompatible': 'OpenAICompatibleProviderSpec',
            'openai-compatible': 'OpenAICompatibleProviderSpec',
            'Azure': 'AzureProviderSpec',
            'azure': 'AzureProviderSpec',
            'azure-responses': 'AzureProviderSpec',
            'MyGateway': 'MyGatewayProviderSpec',
            'gateway/chat': 'GatewayProviderSpec',
        }
    )
    assert {'OpenAI', 'openai', 'Azure', 'azure', 'OpenAICodex'} <= names_without_arguments
    # Every name a spec takes is in the schema, for each provider whose optional dependencies are installed.
    from pydantic_ai.providers.gateway import UpstreamProvider

    upstreams = [value for literal in get_args(UpstreamProvider) for value in get_args(literal)]
    expected_names = {f'gateway/{upstream}' for upstream in upstreams}
    for spec_provider in SPEC_PROVIDERS:
        if all(_package_installed(package) for package in spec_provider.packages):
            expected_names |= {*spec_provider.names, spec_provider.class_key}
    assert expected_names - (names_without_arguments | names_with_arguments.keys()) == set()
    assert 'OpenAICompatible' not in names_without_arguments
    assert 'MyGateway' not in names_without_arguments
    assert remove_schema_descriptions(
        {
            name: defs[name]
            for name in ['OpenAICompatibleProviderSpec', 'GatewayProviderSpec', 'MyGatewayProviderSpec', 'EnvVar']
        }
    ) == snapshot(
        {
            'OpenAICompatibleProviderSpec': {
                'additionalProperties': False,
                'properties': {
                    'name': {'title': 'Name', 'type': 'string'},
                    'base_url': {'title': 'Base Url', 'type': 'string'},
                    'api_key': {'anyOf': [{'$ref': '#/$defs/EnvVar'}, {'type': 'null'}]},
                    'canonical_system': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Canonical System'},
                    'compatible_systems': {'items': {'type': 'string'}, 'title': 'Compatible Systems', 'type': 'array'},
                },
                'required': ['name', 'base_url'],
                'title': 'OpenAICompatibleProviderSpec',
                'type': 'object',
            },
            'GatewayProviderSpec': {
                'additionalProperties': False,
                'properties': {
                    'route': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Route'},
                    'api_key': {'anyOf': [{'$ref': '#/$defs/EnvVar'}, {'type': 'null'}]},
                    'base_url': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Base Url'},
                },
                'title': 'GatewayProviderSpec',
                'type': 'object',
            },
            'MyGatewayProviderSpec': {
                'additionalProperties': False,
                'properties': {'region': {'title': 'Region', 'type': 'string'}, 'api_key': {'$ref': '#/$defs/EnvVar'}},
                'required': ['region', 'api_key'],
                'title': 'MyGatewayProviderSpec',
                'type': 'object',
            },
            'EnvVar': {
                'additionalProperties': False,
                'properties': {'env': {'title': 'Env', 'type': 'string'}},
                'required': ['env'],
                'title': 'EnvVar',
                'type': 'object',
            },
        }
    )


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_spec_provider_names() -> None:
    """Each provider in the table imports as the built-in class with its class-style name, and they cover every provider."""
    # Unit (not VCR): this guards the provider table against drift from the provider classes.
    resolved: set[type[Provider[Any]]] = set()
    for spec_provider in SPEC_PROVIDERS:
        if not all(_package_installed(package) for package in spec_provider.packages):  # pragma: lax no cover
            continue
        provider_class = _builtin_provider_class(spec_provider)
        assert provider_class.get_serialization_name() == spec_provider.class_key
        resolved.add(provider_class)

    all_classes: set[type[Provider[Any]]] = set()
    # The embedding and voice providers are left out on purpose, since a spec's model is a chat model; their modules
    # aren't imported, as their SDKs take seconds to import.
    non_chat_modules = {'deepgram', 'elevenlabs', 'fishaudio', 'sentence_transformers', 'voyageai'}
    for module_info in pkgutil.iter_modules(pydantic_ai.providers.__path__):
        if module_info.name.startswith('_') or module_info.name in non_chat_modules:
            continue
        try:
            module = importlib.import_module(f'pydantic_ai.providers.{module_info.name}')
        except ImportError:  # pragma: lax no cover
            continue
        members: list[Any] = list(vars(module).values())
        provider_classes = [
            cast(type[Provider[Any]], cls) for cls in members if isinstance(cls, type) and issubclass(cls, Provider)
        ]
        all_classes.update(
            cls for cls in provider_classes if cls.__module__ == module.__name__ and not inspect.isabstract(cls)
        )
    # Left out on purpose: a provider a spec can't configure, a deprecated one, and the one that runs the user's own
    # Claude Code login, which is for the user's own code rather than a shareable spec.
    # Those whose optional dependencies aren't installed aren't found at all.
    left_out = {cls.__name__ for cls in all_classes - resolved}
    claude_agent = {'ClaudeAgentProvider'} if _package_installed('claude_agent_sdk') else set[str]()
    assert left_out == {'GitHubProvider', 'OpenAIChatGPTProvider', 'OpenAIDecisionsProvider', *claude_agent}


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_every_spec_provider_api_key_takes_secret_str() -> None:
    """Every built-in provider a spec takes marks its `api_key` as a secret, so a spec can only reference an env var."""
    # Unit (not VCR): this reads provider signatures.
    missing: list[str] = []
    for spec_provider in SPEC_PROVIDERS:
        if not all(_package_installed(package) for package in spec_provider.packages):  # pragma: lax no cover
            continue
        hints = get_type_hints(_provider_spec_target(_builtin_provider_class(spec_provider)))
        if 'api_key' in hints and SecretStr not in get_args(hints['api_key']):
            missing.append(spec_provider.class_key)
    # The table, which the schema is built from, marks the same arguments as secrets.
    assert (
        [
            spec_provider.class_key
            for spec_provider in SPEC_PROVIDERS
            for argument in spec_provider.arguments
            if argument.name == 'api_key' and not argument.secret
        ]
        == missing
        == []
    )


def test_model_spec_json_schema_imports_no_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """The schema lists the built-in providers from the provider table, so generating it imports none of them."""
    # Unit (not VCR): this checks which modules generating the schema imports. It records import statements and
    # `importlib.import_module` calls rather than reading `sys.modules`, since other tests import the providers too.
    imported: list[str] = []
    real_import = builtins.__import__
    real_import_module = importlib.import_module

    def record_import(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] | list[str] | None = (),
        level: int = 0,
    ) -> Any:
        # A relative import, like `from .anthropic import AnthropicProvider` in `pydantic_ai.providers`, is resolved.
        package = (globals or {}).get('__package__') or ''
        module = '.'.join(filter(None, [package.rsplit('.', level - 1)[0] if level else '', name]))
        imported.extend([module, *(f'{module}.{item}' for item in fromlist or ())])
        return real_import(name, globals, locals, fromlist, level)

    # Generating the schema calls `importlib.import_module` only to load capability modules a worker hasn't loaded yet.
    def record_import_module(name: str, package: str | None = None) -> Any:  # pragma: lax no cover
        imported.append(name)
        return real_import_module(name, package)

    monkeypatch.setattr(builtins, '__import__', record_import)
    monkeypatch.setattr(importlib, 'import_module', record_import_module)
    schema = AgentSpec.model_json_schema_with_capabilities()
    monkeypatch.undo()

    providers = {spec_provider.module for spec_provider in SPEC_PROVIDERS} | {
        package for spec_provider in SPEC_PROVIDERS for package in spec_provider.packages
    }
    assert (
        sorted({name for name in imported if name in providers or name.startswith(tuple(f'{p}.' for p in providers))})
        == []
    )
    provider_names = {
        name
        for item in schema['$defs']['ModelSpec']['properties']['provider']['anyOf']
        for name in ([item['const']] if 'const' in item else item['properties'])
    }
    assert {
        spec_provider.class_key
        for spec_provider in SPEC_PROVIDERS
        if all(_package_installed(package) for package in spec_provider.packages)
    } <= provider_names


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_custom_provider_redefining_init(monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom provider that only redefines `__init__` takes its arguments, not those of a `from_spec` it inherits."""
    # Unit (not VCR): this builds the schema and the model, which sends no request.
    monkeypatch.setenv('MY_SERVICE_API_KEY', 'service-key')

    class MyServiceProvider(OpenAICompatibleProvider):
        def __init__(self, *, api_key: SecretStr | None = None) -> None:
            super().__init__('my-service', base_url='https://my.example.com/v1', api_key=api_key)

    schema = AgentSpec.model_json_schema_with_capabilities(custom_provider_types=[MyServiceProvider])
    agent = Agent.from_spec(
        _model_spec({'MyService': {'api_key': {'env': 'MY_SERVICE_API_KEY'}}}),
        custom_provider_types=[MyServiceProvider],
    )

    assert list(schema['$defs']['MyServiceProviderSpec']['properties']) == ['api_key']
    assert isinstance(agent.model, OpenAIChatModel)
    provider = agent.model._provider  # pyright: ignore[reportPrivateUsage]
    assert isinstance(provider, MyServiceProvider)
    assert provider.client.api_key == 'service-key'


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_custom_provider_without_arguments_json_schema() -> None:
    """A custom provider whose spec takes no arguments is listed by its name alone."""
    # Unit (not VCR): the schema is generated from the custom class, not from any API response.

    class FixedGatewayProvider(MyGatewayProvider):
        @classmethod
        def from_spec(cls) -> Self:  # pyright: ignore[reportIncompatibleMethodOverride]
            return cls(base_url='https://gateway.example.com/v1')

    schema = AgentSpec.model_json_schema_with_capabilities(custom_provider_types=[FixedGatewayProvider])
    provider_items = schema['$defs']['ModelSpec']['properties']['provider']['anyOf']
    assert {'const': 'FixedGateway', 'type': 'string'} in provider_items
    assert 'FixedGateway' not in _provider_argument_defs(schema)


def test_package_installed() -> None:
    # Unit (not VCR): this checks for packages without importing them.
    assert _package_installed('pydantic')
    assert not _package_installed('pydantic_ai_no_such_package')
    assert not _package_installed('pydantic_ai_no_such_package.submodule')


@pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
def test_custom_provider_shares_built_in_class_name() -> None:
    """A custom provider class with a built-in provider's class name keeps both definitions of arguments apart."""
    # Unit (not VCR): the schema is generated from the provider table and the custom class, not from any API response.

    class OpenAICompatibleProvider(MyGatewayProvider):
        @classmethod
        def get_serialization_name(cls) -> str | None:
            return 'MyCompatible'

    schema = AgentSpec.model_json_schema_with_capabilities(custom_provider_types=[OpenAICompatibleProvider])
    assert {
        name: _provider_argument_defs(schema)[name]
        for name in ['OpenAICompatible', 'openai-compatible', 'MyCompatible']
    } == snapshot(
        {
            'OpenAICompatible': 'pydantic_ai__providers__openai_compatible__OpenAICompatibleProviderSpec',
            'openai-compatible': 'pydantic_ai__providers__openai_compatible__OpenAICompatibleProviderSpec',
            'MyCompatible': 'OpenAICompatibleProviderSpec',
        }
    )
    assert schema['$defs']['OpenAICompatibleProviderSpec']['required'] == ['region', 'api_key']


def test_provider_client_types_unknown() -> None:
    """A client type that isn't a class, like a custom provider's type variable, makes the provider/model check skip."""
    # Unit (not VCR): no built-in provider declares such a client type.
    client_t = TypeVar('client_t')

    class GenericClientProvider(Provider[client_t]):
        pass

    assert _provider_client_types(GenericClientProvider) is None


def test_agent_from_spec_capabilities_merged():
    @dataclass
    class ExtraCap(AbstractCapability):
        pass

    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [{'WebSearch': {'local': 'duckduckgo'}}],
        },
        capabilities=[ExtraCap()],
    )
    # Should have both the WebSearch capability from spec and ExtraCap from arg
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    assert any(isinstance(c, WebSearch) for c in children)
    assert any(isinstance(c, ExtraCap) for c in children)


def _subclasses(cls: type) -> Iterator[type]:
    for subclass in cls.__subclasses__():
        yield subclass
        yield from _subclasses(subclass)


def _open_nested_dataclass_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop the `additionalProperties: false` that Pydantic 2.14 adds to nested stdlib-dataclass definitions.

    From 2.14, the schema model's `extra='forbid'` also reaches the stdlib dataclasses it nests (the native
    tool configs and `ToolOrOutput`), where earlier versions left their definitions open. Dropping it from those
    definitions keeps the snapshot stable across the supported pydantic range; every other definition keeps it.
    """
    dataclass_names = {cls.__name__ for cls in _subclasses(AbstractNativeTool)} | {ToolOrOutput.__name__}
    defs = {
        name: {k: v for k, v in definition.items() if not (name in dataclass_names and k == 'additionalProperties')}
        for name, definition in schema['$defs'].items()
    }
    return {**schema, '$defs': defs}


def _without_provider_schemas(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop the provider schemas of a model spec, which vary with the installed provider packages.

    `test_model_spec_json_schema` covers them.
    """
    defs = {
        name: definition
        for name, definition in schema['$defs'].items()
        if not name.endswith('ProviderSpec') and name not in ('EnvVar', 'HttpRetryOptions')
    }
    model_spec = defs['ModelSpec']
    defs['ModelSpec'] = {**model_spec, 'properties': {**model_spec['properties'], 'provider': {}}}
    return {**schema, '$defs': defs}


def test_model_json_schema_with_capabilities():
    # Unit (not VCR): this pins the generated JSON-schema/capabilities mapping, which is built internally
    # from the known-model enum and never produced by any API response — no cassette could exercise it.
    pytest.importorskip('mcp', reason='schema varies without mcp package')
    schema = _without_provider_schemas(_open_nested_dataclass_defs(AgentSpec.model_json_schema_with_capabilities()))
    assert remove_schema_descriptions(schema) == snapshot(
        {
            '$defs': {
                'AdvisorProviderSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'anthropic': {'$ref': '#/$defs/AnthropicAdvisorToolSettings'},
                        'openrouter': {'$ref': '#/$defs/OpenRouterAdvisorToolSettings'},
                    },
                    'title': 'AdvisorProviderSettings',
                    'type': 'object',
                },
                'AdvisorTool': {
                    'properties': {
                        'kind': {'default': 'advisor', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'provider_settings': {
                            'anyOf': [{'$ref': '#/$defs/AdvisorProviderSettings'}, {'type': 'null'}],
                            'default': None,
                        },
                        'model': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'claude-fable-5-2',
                                        'claude-opus-5-6',
                                        'claude-sonnet-5-6',
                                        'claude-haiku-5-5',
                                        'claude-opus-4-8',
                                        'claude-sonnet-4-6',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'string'},
                            ],
                            'title': 'Model',
                        },
                        'max_uses': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Max Uses',
                        },
                        'max_tokens': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Max Tokens',
                        },
                        'caching': {
                            'deprecated': True,
                            'anyOf': [{'enum': ['5m', '1h'], 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Caching',
                        },
                    },
                    'required': ['model'],
                    'title': 'AdvisorTool',
                    'type': 'object',
                },
                'AgentRetries': {
                    'additionalProperties': False,
                    'properties': {
                        'tools': {'title': 'Tools', 'type': 'integer'},
                        'output': {'title': 'Output', 'type': 'integer'},
                    },
                    'title': 'AgentRetries',
                    'type': 'object',
                },
                'AnthropicAdvisorToolSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'caching': {'enum': ['5m', '1h'], 'title': 'Caching', 'type': 'string'},
                    },
                    'title': 'AnthropicAdvisorToolSettings',
                    'type': 'object',
                },
                'AnthropicWebFetchToolSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'enable_citations': {'title': 'Enable Citations', 'type': 'boolean'},
                        'max_content_tokens': {'title': 'Max Content Tokens', 'type': 'integer'},
                        'use_cache': {'title': 'Use Cache', 'type': 'boolean'},
                        'response_inclusion': {
                            'enum': ['full', 'excluded'],
                            'title': 'Response Inclusion',
                            'type': 'string',
                        },
                    },
                    'title': 'AnthropicWebFetchToolSettings',
                    'type': 'object',
                },
                'AnthropicWebSearchToolSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'response_inclusion': {
                            'enum': ['full', 'excluded'],
                            'title': 'Response Inclusion',
                            'type': 'string',
                        }
                    },
                    'title': 'AnthropicWebSearchToolSettings',
                    'type': 'object',
                },
                'CacheConfig': {
                    'additionalProperties': False,
                    'properties': {
                        'retention': {'enum': ['5m', '30m', '1h', '12h'], 'title': 'Retention', 'type': 'string'},
                        'messages': {'title': 'Messages', 'type': 'boolean'},
                    },
                    'title': 'CacheConfig',
                    'type': 'object',
                },
                'CodeExecutionTool': {
                    'properties': {
                        'kind': {'default': 'code_execution', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'files': {
                            'anyOf': [{'items': {'$ref': '#/$defs/UploadedFile'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Files',
                        },
                    },
                    'title': 'CodeExecutionTool',
                    'type': 'object',
                },
                'ComputerTool': {
                    'properties': {
                        'kind': {'default': 'computer', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'display_size': {
                            'maxItems': 2,
                            'minItems': 2,
                            'prefixItems': [{'type': 'integer'}, {'type': 'integer'}],
                            'title': 'Display Size',
                            'type': 'array',
                        },
                    },
                    'required': ['display_size'],
                    'title': 'ComputerTool',
                    'type': 'object',
                },
                'FileSearchProviderSettings': {
                    'additionalProperties': True,
                    'properties': {'xai': {'$ref': '#/$defs/XaiFileSearchToolSettings'}},
                    'title': 'FileSearchProviderSettings',
                    'type': 'object',
                },
                'FileSearchTool': {
                    'properties': {
                        'kind': {'default': 'file_search', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'provider_settings': {
                            'anyOf': [{'$ref': '#/$defs/FileSearchProviderSettings'}, {'type': 'null'}],
                            'default': None,
                        },
                        'file_store_ids': {'items': {'type': 'string'}, 'title': 'File Store Ids', 'type': 'array'},
                        'max_num_results': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Max Num Results',
                        },
                        'instructions': {
                            'deprecated': True,
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Instructions',
                        },
                        'retrieval_mode': {
                            'deprecated': True,
                            'anyOf': [{'enum': ['hybrid', 'semantic', 'keyword'], 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Retrieval Mode',
                        },
                    },
                    'required': ['file_store_ids'],
                    'title': 'FileSearchTool',
                    'type': 'object',
                },
                'ImageGenerationProviderSettings': {
                    'additionalProperties': True,
                    'properties': {'openai': {'$ref': '#/$defs/OpenAIImageGenerationToolSettings'}},
                    'title': 'ImageGenerationProviderSettings',
                    'type': 'object',
                },
                'ImageGenerationTool': {
                    'properties': {
                        'kind': {'default': 'image_generation', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'provider_settings': {
                            'anyOf': [{'$ref': '#/$defs/ImageGenerationProviderSettings'}, {'type': 'null'}],
                            'default': None,
                        },
                        'action': {
                            'deprecated': True,
                            'default': 'auto',
                            'enum': ['generate', 'edit', 'auto'],
                            'title': 'Action',
                            'type': 'string',
                        },
                        'background': {
                            'deprecated': True,
                            'default': 'auto',
                            'enum': ['transparent', 'opaque', 'auto'],
                            'title': 'Background',
                            'type': 'string',
                        },
                        'input_fidelity': {
                            'deprecated': True,
                            'anyOf': [{'enum': ['high', 'low'], 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Input Fidelity',
                        },
                        'moderation': {
                            'deprecated': True,
                            'default': 'auto',
                            'enum': ['auto', 'low'],
                            'title': 'Moderation',
                            'type': 'string',
                        },
                        'model': {
                            'deprecated': True,
                            'anyOf': [
                                {
                                    'enum': [
                                        'gpt-image-2.6-flare',
                                        'gpt-image-2.6-sunburst',
                                        'gpt-image-2.5-flare',
                                        'gpt-image-2',
                                        'gpt-image-1.5',
                                        'gpt-image-1-mini',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'string'},
                                {'type': 'null'},
                            ],
                            'default': None,
                            'title': 'Model',
                        },
                        'output_compression': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Output Compression',
                        },
                        'output_format': {
                            'anyOf': [{'enum': ['png', 'webp', 'jpeg'], 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Output Format',
                        },
                        'partial_images': {
                            'deprecated': True,
                            'default': 0,
                            'title': 'Partial Images',
                            'type': 'integer',
                        },
                        'quality': {
                            'deprecated': True,
                            'default': 'auto',
                            'enum': ['low', 'medium', 'high', 'xhigh', 'max', 'auto'],
                            'title': 'Quality',
                            'type': 'string',
                        },
                        'size': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'auto',
                                        '1024x1024',
                                        '1024x1536',
                                        '1536x1024',
                                        '512',
                                        '1K',
                                        '2K',
                                        '4K',
                                        '8K',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'null'},
                            ],
                            'default': None,
                            'title': 'Size',
                        },
                        'aspect_ratio': {
                            'anyOf': [
                                {
                                    'enum': ['21:9', '16:9', '4:3', '3:2', '1:1', '9:16', '3:4', '2:3', '5:4', '4:5'],
                                    'type': 'string',
                                },
                                {'type': 'null'},
                            ],
                            'default': None,
                            'title': 'Aspect Ratio',
                        },
                    },
                    'title': 'ImageGenerationTool',
                    'type': 'object',
                },
                'KnownModelName': {
                    'enum': [
                        'anthropic:claude-fable-5-2',
                        'anthropic:claude-haiku-4-5',
                        'anthropic:claude-haiku-5-5',
                        'anthropic:claude-opus-4-8',
                        'anthropic:claude-opus-5-5',
                        'anthropic:claude-opus-5-6',
                        'anthropic:claude-sonnet-4-6',
                        'anthropic:claude-sonnet-5-5',
                        'anthropic:claude-sonnet-5-6',
                        'bedrock-mantle:openai.gpt-5.6-luna',
                        'bedrock-mantle:openai.gpt-5.6-sol',
                        'bedrock-mantle:openai.gpt-5.6-terra',
                        'bedrock-mantle:openai.gpt-6-astra',
                        'bedrock-mantle:openai.gpt-6-luna',
                        'bedrock-mantle:openai.gpt-6.1-sol',
                        'bedrock-mantle:openai.gpt-6.1-terra',
                        'bedrock-mantle:openai.gpt-oss-120b',
                        'bedrock-mantle:openai.gpt-oss-20b',
                        'bedrock:deepseek.v3.2',
                        'bedrock:global.amazon.ergo-1.0',
                        'bedrock:global.amazon.nova-2-lite-v1:0',
                        'bedrock:global.anthropic.claude-fable-5-2',
                        'bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0',
                        'bedrock:global.anthropic.claude-haiku-5-5',
                        'bedrock:global.anthropic.claude-opus-4-8',
                        'bedrock:global.anthropic.claude-opus-5-5',
                        'bedrock:global.anthropic.claude-opus-5-6',
                        'bedrock:global.anthropic.claude-sonnet-4-6',
                        'bedrock:global.anthropic.claude-sonnet-5-5',
                        'bedrock:global.anthropic.claude-sonnet-5-6',
                        'bedrock:global.moonshotai.kimi-k3',
                        'bedrock:global.moonshotai.kimi-k3.1',
                        'bedrock:global.openai.gpt-5.6-luna',
                        'bedrock:global.openai.gpt-5.6-sol',
                        'bedrock:global.openai.gpt-5.6-terra',
                        'bedrock:global.openai.gpt-6-astra',
                        'bedrock:global.openai.gpt-6-luna',
                        'bedrock:global.openai.gpt-6.1-sol',
                        'bedrock:global.openai.gpt-6.1-terra',
                        'bedrock:global.openai.gpt-6.2-astra',
                        'bedrock:global.openai.gpt-6.2-sol',
                        'bedrock:global.openai.gpt-6.3-astra',
                        'bedrock:global.xai.grok-4.7',
                        'bedrock:global.zai.glm-5.3',
                        'bedrock:google.gemma-3-27b-it',
                        'bedrock:minimax.minimax-m2.5',
                        'bedrock:mistral.devstral-2-123b',
                        'bedrock:mistral.magistral-small-2509',
                        'bedrock:mistral.ministral-3-14b-instruct',
                        'bedrock:mistral.mistral-large-3-675b-instruct',
                        'bedrock:moonshotai.kimi-k2.5',
                        'bedrock:nvidia.nemotron-nano-3-30b',
                        'bedrock:nvidia.nemotron-super-3-120b',
                        'bedrock:openai.gpt-oss-120b-1:0',
                        'bedrock:openai.gpt-oss-20b-1:0',
                        'bedrock:qwen.qwen3-coder-next',
                        'bedrock:qwen.qwen3-next-80b-a3b',
                        'bedrock:qwen.qwen3-vl-235b-a22b',
                        'bedrock:us.amazon.nova-lite-v1:0',
                        'bedrock:us.amazon.nova-micro-v1:0',
                        'bedrock:us.amazon.nova-premier-v1:0',
                        'bedrock:us.amazon.nova-pro-v1:0',
                        'bedrock:us.deepseek.r1-v1:0',
                        'bedrock:us.meta.llama3-3-70b-instruct-v1:0',
                        'bedrock:us.meta.llama4-maverick-17b-instruct-v1:0',
                        'bedrock:us.meta.llama4-scout-17b-instruct-v1:0',
                        'bedrock:us.mistral.pixtral-large-2502-v1:0',
                        'bedrock:us.writer.palmyra-x5-v1:0',
                        'bedrock:zai.glm-4.7',
                        'cerebras:gpt-oss-120b',
                        'cerebras:qwen-3.8-27b',
                        'cloudflare-decisions:@cf/cloudflare/clef',
                        'cloudflare-decisions:@cf/cloudflare/clef-flash',
                        'cloudflare:@cf/meta/llama-4-scout-17b-16e-instruct',
                        'cloudflare:@cf/openai/gpt-oss-20b',
                        'cohere:command-a-03-2025',
                        'cohere:command-a-plus-05-2026',
                        'cohere:command-a-reasoning-08-2025',
                        'cohere:command-a-vision-07-2025',
                        'cohere:command-r-08-2024',
                        'cohere:command-r-plus-08-2024',
                        'cohere:command-r7b-12-2024',
                        'crusoe:deepseek-ai/DeepSeek-V4.1-Flash',
                        'crusoe:google/gemma-4-31b-it',
                        'crusoe:nvidia/Nemotron-3-Nano-Omni-Reasoning-30B-A3B',
                        'crusoe:nvidia/nemotron-3.5-lightning-30b-a3b',
                        'crusoe:nvidia/nemotron-3.5-super-vl-120b-a12b',
                        'crusoe:openai/gpt-oss-120b',
                        'crusoe:qwen/Qwen3.8-27B',
                        'crusoe:zai-org/GLM-5.3',
                        'crusoe:zai-org/GLM-5.3-Flash',
                        'deepseek:deepseek-flash',
                        'deepseek:deepseek-v4-pro',
                        'gateway/anthropic:claude-fable-5-2',
                        'gateway/anthropic:claude-haiku-4-5',
                        'gateway/anthropic:claude-haiku-5-5',
                        'gateway/anthropic:claude-opus-4-8',
                        'gateway/anthropic:claude-opus-5-5',
                        'gateway/anthropic:claude-opus-5-6',
                        'gateway/anthropic:claude-sonnet-4-6',
                        'gateway/anthropic:claude-sonnet-5-5',
                        'gateway/anthropic:claude-sonnet-5-6',
                        'gateway/bedrock:deepseek.v3.2',
                        'gateway/bedrock:global.amazon.ergo-1.0',
                        'gateway/bedrock:global.amazon.nova-2-lite-v1:0',
                        'gateway/bedrock:global.anthropic.claude-fable-5-2',
                        'gateway/bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0',
                        'gateway/bedrock:global.anthropic.claude-haiku-5-5',
                        'gateway/bedrock:global.anthropic.claude-opus-4-8',
                        'gateway/bedrock:global.anthropic.claude-opus-5-5',
                        'gateway/bedrock:global.anthropic.claude-opus-5-6',
                        'gateway/bedrock:global.anthropic.claude-sonnet-4-6',
                        'gateway/bedrock:global.anthropic.claude-sonnet-5-5',
                        'gateway/bedrock:global.anthropic.claude-sonnet-5-6',
                        'gateway/bedrock:global.moonshotai.kimi-k3',
                        'gateway/bedrock:global.moonshotai.kimi-k3.1',
                        'gateway/bedrock:global.openai.gpt-5.6-luna',
                        'gateway/bedrock:global.openai.gpt-5.6-sol',
                        'gateway/bedrock:global.openai.gpt-5.6-terra',
                        'gateway/bedrock:global.openai.gpt-6-astra',
                        'gateway/bedrock:global.openai.gpt-6-luna',
                        'gateway/bedrock:global.openai.gpt-6.1-sol',
                        'gateway/bedrock:global.openai.gpt-6.1-terra',
                        'gateway/bedrock:global.openai.gpt-6.2-astra',
                        'gateway/bedrock:global.openai.gpt-6.2-sol',
                        'gateway/bedrock:global.openai.gpt-6.3-astra',
                        'gateway/bedrock:global.xai.grok-4.7',
                        'gateway/bedrock:google.gemma-3-27b-it',
                        'gateway/bedrock:minimax.minimax-m2.5',
                        'gateway/bedrock:mistral.devstral-2-123b',
                        'gateway/bedrock:mistral.magistral-small-2509',
                        'gateway/bedrock:mistral.ministral-3-14b-instruct',
                        'gateway/bedrock:mistral.mistral-large-3-675b-instruct',
                        'gateway/bedrock:moonshotai.kimi-k2.5',
                        'gateway/bedrock:nvidia.nemotron-nano-3-30b',
                        'gateway/bedrock:nvidia.nemotron-super-3-120b',
                        'gateway/bedrock:openai.gpt-oss-120b-1:0',
                        'gateway/bedrock:openai.gpt-oss-20b-1:0',
                        'gateway/bedrock:qwen.qwen3-coder-next',
                        'gateway/bedrock:qwen.qwen3-next-80b-a3b',
                        'gateway/bedrock:qwen.qwen3-vl-235b-a22b',
                        'gateway/bedrock:us.amazon.nova-premier-v1:0',
                        'gateway/bedrock:us.meta.llama4-maverick-17b-instruct-v1:0',
                        'gateway/bedrock:us.meta.llama4-scout-17b-instruct-v1:0',
                        'gateway/bedrock:us.mistral.pixtral-large-2502-v1:0',
                        'gateway/bedrock:us.writer.palmyra-x5-v1:0',
                        'gateway/bedrock:zai.glm-4.7',
                        'gateway/google-cloud:gemini-3-pro-image',
                        'gateway/google-cloud:gemini-3.1-flash-image',
                        'gateway/google-cloud:gemini-3.1-flash-lite',
                        'gateway/google-cloud:gemini-3.1-flash-lite-image',
                        'gateway/google-cloud:gemini-3.1-pro-preview',
                        'gateway/google-cloud:gemini-3.5-flash-lite',
                        'gateway/google-cloud:gemini-3.8-flash',
                        'gateway/google-cloud:gemini-4-argon',
                        'gateway/google-cloud:gemini-4-carbon',
                        'gateway/google-cloud:gemini-4-hydrogen',
                        'gateway/google-cloud:gemini-4-neon',
                        'gateway/google-cloud:gemini-helium',
                        'gateway/google-cloud:gemini-nano-banana-2.1',
                        'gateway/google-cloud:gemini-nano-banana-3',
                        'gateway/google:gemini-3-pro-image',
                        'gateway/google:gemini-3.1-flash-image',
                        'gateway/google:gemini-3.1-flash-lite',
                        'gateway/google:gemini-3.1-flash-lite-image',
                        'gateway/google:gemini-3.1-pro-preview',
                        'gateway/google:gemini-3.5-flash-lite',
                        'gateway/google:gemini-3.8-flash',
                        'gateway/google:gemini-4-argon',
                        'gateway/google:gemini-4-carbon',
                        'gateway/google:gemini-4-hydrogen',
                        'gateway/google:gemini-4-neon',
                        'gateway/google:gemini-helium',
                        'gateway/google:gemini-nano-banana-2.1',
                        'gateway/google:gemini-nano-banana-3',
                        'gateway/groq:openai/gpt-oss-120b',
                        'gateway/groq:openai/gpt-oss-20b',
                        'gateway/groq:qwen/qwen3.8-27b',
                        'gateway/openai:gpt-5.6-luna',
                        'gateway/openai:gpt-5.6-sol',
                        'gateway/openai:gpt-5.6-terra',
                        'gateway/openai:gpt-6-astra',
                        'gateway/openai:gpt-6-luna',
                        'gateway/openai:gpt-6.1-sol',
                        'gateway/openai:gpt-6.1-terra',
                        'gateway/openai:gpt-6.2-astra',
                        'gateway/openai:gpt-6.2-sol',
                        'gateway/openai:gpt-6.3-astra',
                        'google-cloud:gemini-3-pro-image',
                        'google-cloud:gemini-3.1-flash-image',
                        'google-cloud:gemini-3.1-flash-lite',
                        'google-cloud:gemini-3.1-flash-lite-image',
                        'google-cloud:gemini-3.1-pro-preview',
                        'google-cloud:gemini-3.5-flash-lite',
                        'google-cloud:gemini-3.8-flash',
                        'google-cloud:gemini-4-argon',
                        'google-cloud:gemini-4-carbon',
                        'google-cloud:gemini-4-hydrogen',
                        'google-cloud:gemini-4-neon',
                        'google-cloud:gemini-helium',
                        'google-cloud:gemini-nano-banana-2.1',
                        'google-cloud:gemini-nano-banana-3',
                        'google-decisions:gemini-decision-1',
                        'google-decisions:gemini-decision-2',
                        'google-interactions:gemini-3-pro-image',
                        'google-interactions:gemini-3.1-flash-image',
                        'google-interactions:gemini-3.1-flash-lite',
                        'google-interactions:gemini-3.1-flash-lite-image',
                        'google-interactions:gemini-3.1-pro-preview',
                        'google-interactions:gemini-3.5-flash-lite',
                        'google-interactions:gemini-3.8-flash',
                        'google-interactions:gemini-4-argon',
                        'google-interactions:gemini-4-carbon',
                        'google-interactions:gemini-4-hydrogen',
                        'google-interactions:gemini-4-neon',
                        'google-interactions:gemini-helium',
                        'google-interactions:gemini-nano-banana-2.1',
                        'google-interactions:gemini-nano-banana-3',
                        'google:gemini-3-pro-image',
                        'google:gemini-3.1-flash-image',
                        'google:gemini-3.1-flash-lite',
                        'google:gemini-3.1-flash-lite-image',
                        'google:gemini-3.1-pro-preview',
                        'google:gemini-3.5-flash-lite',
                        'google:gemini-3.8-flash',
                        'google:gemini-4-argon',
                        'google:gemini-4-carbon',
                        'google:gemini-4-hydrogen',
                        'google:gemini-4-neon',
                        'google:gemini-helium',
                        'google:gemini-nano-banana-2.1',
                        'google:gemini-nano-banana-3',
                        'groq:openai/gpt-oss-120b',
                        'groq:openai/gpt-oss-20b',
                        'groq:qwen/qwen3.8-27b',
                        'heroku:claude-4-5-haiku',
                        'heroku:claude-4-6-sonnet',
                        'heroku:claude-fable-5-1',
                        'heroku:claude-haiku-5-5',
                        'heroku:claude-opus-4-8',
                        'heroku:claude-opus-5-5',
                        'heroku:claude-sonnet-5-5',
                        'heroku:gpt-oss-120b',
                        'heroku:nova-2-lite',
                        'heroku:nova-pro',
                        'huggingface:MiniMaxAI/MiniMax-M3',
                        'huggingface:Qwen/Qwen3.8-27B',
                        'huggingface:deepseek-ai/DeepSeek-V4-Pro',
                        'huggingface:deepseek-ai/DeepSeek-V4.1-Flash',
                        'huggingface:google/gemma-4-31B-it',
                        'huggingface:meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8',
                        'huggingface:moonshotai/Kimi-K3',
                        'huggingface:openai/gpt-oss-120b',
                        'huggingface:zai-org/GLM-5.3',
                        'meta:muse-ember-1.1',
                        'meta:muse-spark-1.3',
                        'meta:muse-spark-1.3-contributor',
                        'meta:muse-wonder-1.0',
                        'mistral:codestral-latest',
                        'mistral:magistral-medium-latest',
                        'mistral:magistral-small-latest',
                        'mistral:ministral-14b-latest',
                        'mistral:ministral-3b-latest',
                        'mistral:ministral-8b-latest',
                        'mistral:mistral-large-latest',
                        'mistral:mistral-medium-latest',
                        'mistral:mistral-small-latest',
                        'moonshotai:kimi-k2.6',
                        'moonshotai:kimi-k2.7-code',
                        'moonshotai:kimi-k2.7-code-highspeed',
                        'moonshotai:kimi-k3',
                        'moonshotai:kimi-k3.1-pro',
                        'moonshotai:kimi-k3.1-pro-highspeed',
                        'openai-chat:gpt-5.6-luna',
                        'openai-chat:gpt-5.6-sol',
                        'openai-chat:gpt-5.6-terra',
                        'openai-chat:gpt-6-astra',
                        'openai-chat:gpt-6-luna',
                        'openai-chat:gpt-6.1-sol',
                        'openai-chat:gpt-6.1-terra',
                        'openai-chat:gpt-6.2-astra',
                        'openai-chat:gpt-6.2-sol',
                        'openai-chat:gpt-6.3-astra',
                        'openai-decisions:gpt-6-luna',
                        'openai:gpt-5.6-luna',
                        'openai:gpt-5.6-sol',
                        'openai:gpt-5.6-terra',
                        'openai:gpt-6-astra',
                        'openai:gpt-6-luna',
                        'openai:gpt-6.1-sol',
                        'openai:gpt-6.1-terra',
                        'openai:gpt-6.2-astra',
                        'openai:gpt-6.2-sol',
                        'openai:gpt-6.3-astra',
                        'snowflake:claude-haiku-4-5',
                        'snowflake:claude-opus-4-8',
                        'snowflake:claude-opus-5-5',
                        'snowflake:claude-sonnet-4-6',
                        'snowflake:claude-sonnet-5-5',
                        'snowflake:llama3.3-70b',
                        'snowflake:llama4-maverick',
                        'snowflake:mistral-large2',
                        'snowflake:mistral-large3',
                        'snowflake:openai-gpt-5.6-luna',
                        'snowflake:openai-gpt-5.6-sol',
                        'snowflake:openai-gpt-5.6-terra',
                        'snowflake:openai-gpt-6-astra',
                        'snowflake:openai-gpt-6-luna',
                        'snowflake:openai-gpt-6-sol',
                        'snowflake:openai-gpt-6.1-terra',
                        'test',
                        'typesafe:jev-latest',
                        'typesafe:jev-preview',
                        'xai:grok-3',
                        'xai:grok-3-mini',
                        'xai:grok-4-1-fast-non-reasoning',
                        'xai:grok-4-1-fast-reasoning',
                        'xai:grok-4.20-multi-agent',
                        'xai:grok-4.3',
                        'xai:grok-4.7',
                        'xai:grok-build-0.1',
                        'zai:glm-4.5-air',
                        'zai:glm-4.6v',
                        'zai:glm-4.7',
                        'zai:glm-4.7-flash',
                        'zai:glm-5-turbo',
                        'zai:glm-5.3',
                        'zai:glm-5.3-flash',
                        'zai:glm-5.3-flashx',
                        'zai:glm-5v-turbo',
                    ],
                    'type': 'string',
                },
                'MCPServerTool': {
                    'properties': {
                        'kind': {'default': 'mcp_server', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'id': {'title': 'Id', 'type': 'string'},
                        'url': {'title': 'Url', 'type': 'string'},
                        'authorization_token': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Authorization Token',
                        },
                        'description': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Description',
                        },
                        'allowed_tools': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Allowed Tools',
                        },
                        'headers': {
                            'anyOf': [{'additionalProperties': {'type': 'string'}, 'type': 'object'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Headers',
                        },
                    },
                    'required': ['id', 'url'],
                    'title': 'MCPServerTool',
                    'type': 'object',
                },
                'MCPSkillsOptions': {
                    'additionalProperties': False,
                    'properties': {'allow_dynamic': {'title': 'Allow Dynamic', 'type': 'boolean'}},
                    'title': 'MCPSkillsOptions',
                    'type': 'object',
                },
                'MemoryTool': {
                    'properties': {
                        'kind': {'default': 'memory', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                    },
                    'title': 'MemoryTool',
                    'type': 'object',
                },
                'ModelSettings': {
                    'properties': {
                        'max_tokens': {'title': 'Max Tokens', 'type': 'integer'},
                        'temperature': {'title': 'Temperature', 'type': 'number'},
                        'top_p': {'title': 'Top P', 'type': 'number'},
                        'top_k': {'title': 'Top K', 'type': 'integer'},
                        'timeout': {'anyOf': [{'type': 'integer'}, {'type': 'number'}], 'title': 'Timeout'},
                        'request_timeout': {'title': 'Request Timeout', 'type': 'number'},
                        'first_event_timeout': {'title': 'First Event Timeout', 'type': 'number'},
                        'framing_announcement': {
                            'enum': ['always', 'when_needed', 'never'],
                            'title': 'Framing Announcement',
                            'type': 'string',
                        },
                        'max_retries': {'title': 'Max Retries', 'type': 'integer'},
                        'parallel_tool_calls': {'title': 'Parallel Tool Calls', 'type': 'boolean'},
                        'tool_choice': {
                            'anyOf': [
                                {'enum': ['none', 'required', 'auto'], 'type': 'string'},
                                {'items': {'type': 'string'}, 'type': 'array'},
                                {'$ref': '#/$defs/ToolOrOutput'},
                                {'type': 'null'},
                            ],
                            'title': 'Tool Choice',
                        },
                        'seed': {'title': 'Seed', 'type': 'integer'},
                        'presence_penalty': {'title': 'Presence Penalty', 'type': 'number'},
                        'frequency_penalty': {'title': 'Frequency Penalty', 'type': 'number'},
                        'logit_bias': {
                            'additionalProperties': {'type': 'integer'},
                            'title': 'Logit Bias',
                            'type': 'object',
                        },
                        'stop_sequences': {'items': {'type': 'string'}, 'title': 'Stop Sequences', 'type': 'array'},
                        'extra_headers': {
                            'additionalProperties': {'type': 'string'},
                            'title': 'Extra Headers',
                            'type': 'object',
                        },
                        'thinking': {
                            'anyOf': [
                                {'type': 'boolean'},
                                {'enum': ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'], 'type': 'string'},
                            ],
                            'title': 'Thinking',
                        },
                        'thinking_summary': {'title': 'Thinking Summary', 'type': 'boolean'},
                        'citations': {'title': 'Citations', 'type': 'boolean'},
                        'cache': {
                            'anyOf': [
                                {'type': 'boolean'},
                                {'enum': ['5m', '30m', '1h', '12h'], 'type': 'string'},
                                {'$ref': '#/$defs/CacheConfig'},
                            ],
                            'title': 'Cache',
                        },
                        'service_tier': {
                            'enum': ['auto', 'default', 'flex', 'priority'],
                            'title': 'Service Tier',
                            'type': 'string',
                        },
                        'extra_body': {'title': 'Extra Body'},
                    },
                    'title': 'ModelSettings',
                    'type': 'object',
                },
                'ModelSpec': {
                    'additionalProperties': False,
                    'properties': {'name': {'title': 'Name', 'type': 'string'}, 'provider': {}},
                    'required': ['name', 'provider'],
                    'title': 'ModelSpec',
                    'type': 'object',
                },
                'OpenAIImageGenerationToolSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'action': {'enum': ['generate', 'edit', 'auto'], 'title': 'Action', 'type': 'string'},
                        'background': {
                            'enum': ['transparent', 'opaque', 'auto'],
                            'title': 'Background',
                            'type': 'string',
                        },
                        'input_fidelity': {'enum': ['high', 'low'], 'title': 'Input Fidelity', 'type': 'string'},
                        'moderation': {'enum': ['auto', 'low'], 'title': 'Moderation', 'type': 'string'},
                        'model': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'gpt-image-2.6-flare',
                                        'gpt-image-2.6-sunburst',
                                        'gpt-image-2.5-flare',
                                        'gpt-image-2',
                                        'gpt-image-1.5',
                                        'gpt-image-1-mini',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'string'},
                            ],
                            'title': 'Model',
                        },
                        'partial_images': {'title': 'Partial Images', 'type': 'integer'},
                        'quality': {
                            'enum': ['low', 'medium', 'high', 'xhigh', 'max', 'auto'],
                            'title': 'Quality',
                            'type': 'string',
                        },
                    },
                    'title': 'OpenAIImageGenerationToolSettings',
                    'type': 'object',
                },
                'OpenRouterAdvisorToolSettings': {
                    'additionalProperties': True,
                    'properties': {'forward_transcript': {'title': 'Forward Transcript', 'type': 'boolean'}},
                    'title': 'OpenRouterAdvisorToolSettings',
                    'type': 'object',
                },
                'OpenRouterWebSearchToolSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'engine': {
                            'anyOf': [
                                {
                                    'enum': ['auto', 'native', 'exa', 'firecrawl', 'parallel', 'perplexity'],
                                    'type': 'string',
                                },
                                {'type': 'string'},
                            ],
                            'title': 'Engine',
                        },
                        'mode': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'instant',
                                        'fast',
                                        'auto',
                                        'deep-lite',
                                        'deep',
                                        'deep-reasoning',
                                        'turbo',
                                        'basic',
                                        'advanced',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'string'},
                            ],
                            'title': 'Mode',
                        },
                        'max_results': {'title': 'Max Results', 'type': 'integer'},
                        'max_total_results': {'title': 'Max Total Results', 'type': 'integer'},
                        'max_characters': {'title': 'Max Characters', 'type': 'integer'},
                    },
                    'title': 'OpenRouterWebSearchToolSettings',
                    'type': 'object',
                },
                'ToolOrOutput': {
                    'properties': {
                        'function_tools': {'items': {'type': 'string'}, 'title': 'Function Tools', 'type': 'array'}
                    },
                    'required': ['function_tools'],
                    'title': 'ToolOrOutput',
                    'type': 'object',
                },
                'ToolSearchTool': {
                    'properties': {
                        'kind': {'default': 'tool_search', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'strategy': {
                            'anyOf': [{'enum': ['bm25', 'regex', 'custom'], 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Strategy',
                        },
                    },
                    'title': 'ToolSearchTool',
                    'type': 'object',
                },
                'UploadedFile': {
                    'properties': {
                        'file_id': {'title': 'File Id', 'type': 'string'},
                        'provider_name': {
                            'enum': [
                                'anthropic',
                                'openai',
                                'google',
                                'google-cloud',
                                'google-gla',
                                'google-vertex',
                                'bedrock',
                                'xai',
                            ],
                            'title': 'Provider Name',
                            'type': 'string',
                        },
                        'vendor_metadata': {
                            'anyOf': [{'additionalProperties': True, 'type': 'object'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Vendor Metadata',
                        },
                        'media_type': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Media Type',
                        },
                        'identifier': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Identifier',
                        },
                        'kind': {
                            'const': 'uploaded-file',
                            'default': 'uploaded-file',
                            'title': 'Kind',
                            'type': 'string',
                        },
                    },
                    'required': ['file_id', 'provider_name'],
                    'title': 'UploadedFile',
                    'type': 'object',
                },
                'WebFetchProviderSettings': {
                    'additionalProperties': True,
                    'properties': {'anthropic': {'$ref': '#/$defs/AnthropicWebFetchToolSettings'}},
                    'title': 'WebFetchProviderSettings',
                    'type': 'object',
                },
                'WebFetchTool': {
                    'properties': {
                        'kind': {'default': 'web_fetch', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'provider_settings': {
                            'anyOf': [{'$ref': '#/$defs/WebFetchProviderSettings'}, {'type': 'null'}],
                            'default': None,
                        },
                        'max_uses': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Max Uses',
                        },
                        'allowed_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Allowed Domains',
                        },
                        'blocked_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Blocked Domains',
                        },
                        'enable_citations': {
                            'default': False,
                            'deprecated': True,
                            'title': 'Enable Citations',
                            'type': 'boolean',
                        },
                        'max_content_tokens': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'deprecated': True,
                            'title': 'Max Content Tokens',
                        },
                    },
                    'title': 'WebFetchTool',
                    'type': 'object',
                },
                'WebSearchProviderSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'anthropic': {'$ref': '#/$defs/AnthropicWebSearchToolSettings'},
                        'openrouter': {'$ref': '#/$defs/OpenRouterWebSearchToolSettings'},
                    },
                    'title': 'WebSearchProviderSettings',
                    'type': 'object',
                },
                'WebSearchTool': {
                    'properties': {
                        'kind': {'default': 'web_search', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'provider_settings': {
                            'anyOf': [{'$ref': '#/$defs/WebSearchProviderSettings'}, {'type': 'null'}],
                            'default': None,
                        },
                        'search_context_size': {
                            'default': 'medium',
                            'enum': ['low', 'medium', 'high'],
                            'title': 'Search Context Size',
                            'type': 'string',
                        },
                        'user_location': {
                            'anyOf': [{'$ref': '#/$defs/WebSearchUserLocation'}, {'type': 'null'}],
                            'default': None,
                        },
                        'blocked_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Blocked Domains',
                        },
                        'allowed_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Allowed Domains',
                        },
                        'max_uses': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Max Uses',
                        },
                        'external_web_access': {
                            'anyOf': [{'type': 'boolean'}, {'type': 'null'}],
                            'default': None,
                            'title': 'External Web Access',
                        },
                    },
                    'title': 'WebSearchTool',
                    'type': 'object',
                },
                'WebSearchUserLocation': {
                    'additionalProperties': False,
                    'properties': {
                        'city': {'title': 'City', 'type': 'string'},
                        'country': {'title': 'Country', 'type': 'string'},
                        'region': {'title': 'Region', 'type': 'string'},
                        'timezone': {'title': 'Timezone', 'type': 'string'},
                    },
                    'title': 'WebSearchUserLocation',
                    'type': 'object',
                },
                'XSearchTool': {
                    'properties': {
                        'kind': {'default': 'x_search', 'title': 'Kind', 'type': 'string'},
                        'optional': {'default': False, 'title': 'Optional', 'type': 'boolean'},
                        'allowed_x_handles': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Allowed X Handles',
                        },
                        'excluded_x_handles': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'default': None,
                            'title': 'Excluded X Handles',
                        },
                        'from_date': {
                            'anyOf': [{'format': 'date-time', 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'From Date',
                        },
                        'to_date': {
                            'anyOf': [{'format': 'date-time', 'type': 'string'}, {'type': 'null'}],
                            'default': None,
                            'title': 'To Date',
                        },
                        'enable_image_understanding': {
                            'default': False,
                            'title': 'Enable Image Understanding',
                            'type': 'boolean',
                        },
                        'enable_video_understanding': {
                            'default': False,
                            'title': 'Enable Video Understanding',
                            'type': 'boolean',
                        },
                        'include_output': {
                            'default': False,
                            'title': 'Include Output',
                            'type': 'boolean',
                        },
                    },
                    'title': 'XSearchTool',
                    'type': 'object',
                },
                'XaiFileSearchToolSettings': {
                    'additionalProperties': True,
                    'properties': {
                        'instructions': {'title': 'Instructions', 'type': 'string'},
                        'retrieval_mode': {
                            'enum': ['hybrid', 'semantic', 'keyword'],
                            'title': 'Retrieval Mode',
                            'type': 'string',
                        },
                    },
                    'title': 'XaiFileSearchToolSettings',
                    'type': 'object',
                },
                'short_spec_FileUnderstanding': {
                    'additionalProperties': False,
                    'properties': {
                        'FileUnderstanding': {
                            'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}],
                            'title': 'Fileunderstanding',
                        }
                    },
                    'required': ['FileUnderstanding'],
                    'title': 'short_spec_FileUnderstanding',
                    'type': 'object',
                },
                'short_spec_LocalWorkspace': {
                    'additionalProperties': False,
                    'properties': {
                        'LocalWorkspace': {
                            'anyOf': [{'type': 'string'}, {'format': 'path', 'type': 'string'}],
                            'title': 'Localworkspace',
                        }
                    },
                    'required': ['LocalWorkspace'],
                    'title': 'short_spec_LocalWorkspace',
                    'type': 'object',
                },
                'short_spec_NativeTool': {
                    'additionalProperties': False,
                    'properties': {
                        'NativeTool': {
                            'anyOf': [
                                {
                                    'oneOf': [
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/WebSearchTool'},
                                                {'properties': {'kind': {'const': 'web_search'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/XSearchTool'},
                                                {'properties': {'kind': {'const': 'x_search'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/CodeExecutionTool'},
                                                {
                                                    'properties': {'kind': {'const': 'code_execution'}},
                                                    'required': ['kind'],
                                                },
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/WebFetchTool'},
                                                {'properties': {'kind': {'const': 'web_fetch'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/ImageGenerationTool'},
                                                {
                                                    'properties': {'kind': {'const': 'image_generation'}},
                                                    'required': ['kind'],
                                                },
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/MemoryTool'},
                                                {'properties': {'kind': {'const': 'memory'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/ComputerTool'},
                                                {'properties': {'kind': {'const': 'computer'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/MCPServerTool'},
                                                {'properties': {'kind': {'const': 'mcp_server'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/FileSearchTool'},
                                                {
                                                    'properties': {'kind': {'const': 'file_search'}},
                                                    'required': ['kind'],
                                                },
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/AdvisorTool'},
                                                {'properties': {'kind': {'const': 'advisor'}}, 'required': ['kind']},
                                            ]
                                        },
                                        {
                                            'allOf': [
                                                {'$ref': '#/$defs/ToolSearchTool'},
                                                {
                                                    'properties': {'kind': {'const': 'tool_search'}},
                                                    'required': ['kind'],
                                                },
                                            ]
                                        },
                                    ]
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Nativetool',
                        }
                    },
                    'required': ['NativeTool'],
                    'title': 'short_spec_NativeTool',
                    'type': 'object',
                },
                'short_spec_ModelFallback': {
                    'additionalProperties': False,
                    'properties': {
                        'ModelFallback': {
                            'anyOf': [
                                {'$ref': '#/$defs/KnownModelName'},
                                {'type': 'string'},
                                {
                                    'items': {'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}]},
                                    'type': 'array',
                                },
                            ],
                            'title': 'Modelfallback',
                        }
                    },
                    'required': ['ModelFallback'],
                    'title': 'short_spec_ModelFallback',
                    'type': 'object',
                },
                'short_spec_ModelInstructions': {
                    'additionalProperties': False,
                    'properties': {
                        'ModelInstructions': {
                            'allOf': [
                                {'additionalProperties': {'type': 'string'}, 'type': 'object'},
                                {'not': {'propertyNames': {'type': 'string'}, 'type': 'object'}},
                            ],
                            'title': 'Modelinstructions',
                        }
                    },
                    'required': ['ModelInstructions'],
                    'title': 'short_spec_ModelInstructions',
                    'type': 'object',
                },
                'short_spec_MCP': {
                    'additionalProperties': False,
                    'properties': {'MCP': {'title': 'Mcp', 'type': 'string'}},
                    'required': ['MCP'],
                    'title': 'short_spec_MCP',
                    'type': 'object',
                },
                'spec_IncludeToolReturnSchemas': {
                    'additionalProperties': False,
                    'properties': {
                        'IncludeToolReturnSchemas': {'$ref': '#/$defs/spec_params_IncludeToolReturnSchemas'}
                    },
                    'required': ['IncludeToolReturnSchemas'],
                    'title': 'spec_IncludeToolReturnSchemas',
                    'type': 'object',
                },
                'short_spec_WindowsWorkspace': {
                    'additionalProperties': False,
                    'properties': {
                        'WindowsWorkspace': {
                            'anyOf': [{'type': 'string'}, {'format': 'path', 'type': 'string'}],
                            'title': 'Windowsworkspace',
                        }
                    },
                    'required': ['WindowsWorkspace'],
                    'title': 'short_spec_WindowsWorkspace',
                    'type': 'object',
                },
                'spec_ModelFromCredentials': {
                    'additionalProperties': False,
                    'properties': {'ModelFromCredentials': {'$ref': '#/$defs/spec_params_ModelFromCredentials'}},
                    'required': ['ModelFromCredentials'],
                    'title': 'spec_ModelFromCredentials',
                    'type': 'object',
                },
                'spec_BatchModelRequests': {
                    'additionalProperties': False,
                    'properties': {'BatchModelRequests': {'$ref': '#/$defs/spec_params_BatchModelRequests'}},
                    'required': ['BatchModelRequests'],
                    'title': 'spec_BatchModelRequests',
                    'type': 'object',
                },
                'spec_FileUnderstanding': {
                    'additionalProperties': False,
                    'properties': {'FileUnderstanding': {'$ref': '#/$defs/spec_params_FileUnderstanding'}},
                    'required': ['FileUnderstanding'],
                    'title': 'spec_FileUnderstanding',
                    'type': 'object',
                },
                'spec_Caching': {
                    'additionalProperties': False,
                    'properties': {'Caching': {'$ref': '#/$defs/spec_params_Caching'}},
                    'required': ['Caching'],
                    'title': 'spec_Caching',
                    'type': 'object',
                },
                'spec_CompactionThreshold': {
                    'additionalProperties': False,
                    'properties': {'CompactionThreshold': {'$ref': '#/$defs/spec_params_CompactionThreshold'}},
                    'required': ['CompactionThreshold'],
                    'title': 'spec_CompactionThreshold',
                    'type': 'object',
                },
                'spec_Citations': {
                    'additionalProperties': False,
                    'properties': {'Citations': {'$ref': '#/$defs/spec_params_Citations'}},
                    'required': ['Citations'],
                    'title': 'spec_Citations',
                    'type': 'object',
                },
                'short_spec_SetToolMetadata': {
                    'additionalProperties': False,
                    'properties': {
                        'SetToolMetadata': {
                            'anyOf': [
                                {'const': 'all', 'type': 'string'},
                                {'items': {'type': 'string'}, 'type': 'array'},
                                {'additionalProperties': True, 'type': 'object'},
                            ],
                            'title': 'Settoolmetadata',
                        }
                    },
                    'required': ['SetToolMetadata'],
                    'title': 'short_spec_SetToolMetadata',
                    'type': 'object',
                },
                'spec_ReinjectSystemPrompt': {
                    'additionalProperties': False,
                    'properties': {'ReinjectSystemPrompt': {'$ref': '#/$defs/spec_params_ReinjectSystemPrompt'}},
                    'required': ['ReinjectSystemPrompt'],
                    'title': 'spec_ReinjectSystemPrompt',
                    'type': 'object',
                },
                'spec_Instrumentation': {
                    'additionalProperties': False,
                    'properties': {'Instrumentation': {'$ref': '#/$defs/spec_params_Instrumentation'}},
                    'required': ['Instrumentation'],
                    'title': 'spec_Instrumentation',
                    'type': 'object',
                },
                'spec_LocalWorkspace': {
                    'additionalProperties': False,
                    'properties': {'LocalWorkspace': {'$ref': '#/$defs/spec_params_LocalWorkspace'}},
                    'required': ['LocalWorkspace'],
                    'title': 'spec_LocalWorkspace',
                    'type': 'object',
                },
                'spec_Thinking': {
                    'additionalProperties': False,
                    'properties': {'Thinking': {'$ref': '#/$defs/spec_params_Thinking'}},
                    'required': ['Thinking'],
                    'title': 'spec_Thinking',
                    'type': 'object',
                },
                'spec_ModelFallback': {
                    'additionalProperties': False,
                    'properties': {'ModelFallback': {'$ref': '#/$defs/spec_params_ModelFallback'}},
                    'required': ['ModelFallback'],
                    'title': 'spec_ModelFallback',
                    'type': 'object',
                },
                'spec_ModelInstructions': {
                    'additionalProperties': False,
                    'properties': {'ModelInstructions': {'$ref': '#/$defs/spec_params_ModelInstructions'}},
                    'required': ['ModelInstructions'],
                    'title': 'spec_ModelInstructions',
                    'type': 'object',
                },
                'spec_NativeCompaction': {
                    'additionalProperties': False,
                    'properties': {'NativeCompaction': {'$ref': '#/$defs/spec_params_NativeCompaction'}},
                    'required': ['NativeCompaction'],
                    'title': 'spec_NativeCompaction',
                    'type': 'object',
                },
                'spec_ImageGeneration': {
                    'additionalProperties': False,
                    'properties': {'ImageGeneration': {'$ref': '#/$defs/spec_params_ImageGeneration'}},
                    'required': ['ImageGeneration'],
                    'title': 'spec_ImageGeneration',
                    'type': 'object',
                },
                'spec_RaiseContentFilterError': {
                    'additionalProperties': False,
                    'properties': {'RaiseContentFilterError': {'$ref': '#/$defs/spec_params_RaiseContentFilterError'}},
                    'required': ['RaiseContentFilterError'],
                    'title': 'spec_RaiseContentFilterError',
                    'type': 'object',
                },
                'spec_MCP': {
                    'additionalProperties': False,
                    'properties': {'MCP': {'$ref': '#/$defs/spec_params_MCP'}},
                    'required': ['MCP'],
                    'title': 'spec_MCP',
                    'type': 'object',
                },
                'spec_RetryOnModelErrors': {
                    'additionalProperties': False,
                    'properties': {'RetryOnModelErrors': {'$ref': '#/$defs/spec_params_RetryOnModelErrors'}},
                    'required': ['RetryOnModelErrors'],
                    'title': 'spec_RetryOnModelErrors',
                    'type': 'object',
                },
                'spec_PrefixTools': {
                    'additionalProperties': False,
                    'properties': {'PrefixTools': {'$ref': '#/$defs/spec_params_PrefixTools'}},
                    'required': ['PrefixTools'],
                    'title': 'spec_PrefixTools',
                    'type': 'object',
                },
                'spec_ToolSearch': {
                    'additionalProperties': False,
                    'properties': {'ToolSearch': {'$ref': '#/$defs/spec_params_ToolSearch'}},
                    'required': ['ToolSearch'],
                    'title': 'spec_ToolSearch',
                    'type': 'object',
                },
                'spec_params_IncludeToolReturnSchemas': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'tools': {
                            'anyOf': [
                                {'const': 'all', 'type': 'string'},
                                {'items': {'type': 'string'}, 'type': 'array'},
                                {'additionalProperties': True, 'type': 'object'},
                            ],
                            'title': 'Tools',
                        },
                    },
                    'title': 'spec_params_IncludeToolReturnSchemas',
                    'type': 'object',
                },
                'spec_WebFetch': {
                    'additionalProperties': False,
                    'properties': {'WebFetch': {'$ref': '#/$defs/spec_params_WebFetch'}},
                    'required': ['WebFetch'],
                    'title': 'spec_WebFetch',
                    'type': 'object',
                },
                'spec_WindowsWorkspace': {
                    'additionalProperties': False,
                    'properties': {'WindowsWorkspace': {'$ref': '#/$defs/spec_params_WindowsWorkspace'}},
                    'required': ['WindowsWorkspace'],
                    'title': 'spec_WindowsWorkspace',
                    'type': 'object',
                },
                'spec_WebSearch': {
                    'additionalProperties': False,
                    'properties': {'WebSearch': {'$ref': '#/$defs/spec_params_WebSearch'}},
                    'required': ['WebSearch'],
                    'title': 'spec_WebSearch',
                    'type': 'object',
                },
                'spec_params_ModelFromCredentials': {
                    'additionalProperties': False,
                    'properties': {
                        'models': {
                            'anyOf': [
                                {'$ref': '#/$defs/KnownModelName'},
                                {'type': 'string'},
                                {
                                    'items': {'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}]},
                                    'type': 'array',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Models',
                        },
                        'credentials': {
                            'anyOf': [
                                {
                                    'additionalProperties': {
                                        'anyOf': [{'type': 'string'}, {'items': {'type': 'string'}, 'type': 'array'}]
                                    },
                                    'type': 'object',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Credentials',
                        },
                        'fallback_on': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'ModelAPIError',
                                        'ModelHTTPError',
                                        'ModelRateLimitError',
                                        'ModelQuotaExceededError',
                                        'ModelUnavailableError',
                                        'ModelOverloadedError',
                                        'ModelServerError',
                                        'ModelConnectionError',
                                        'ModelTimeoutError',
                                        'ModelRequestRejectedError',
                                        'ModelContextWindowExceededError',
                                        'ModelAuthenticationError',
                                        'ModelNotFoundError',
                                        'ModelSchemaTooComplexError',
                                        'ModelFeatureUnsupportedError',
                                        'ModelRequestTimeout',
                                        'ModelEmptyResponseError',
                                        'ModelInvalidResponseError',
                                        'ContentFilterError',
                                        'OutputTokenLimitExceeded',
                                        'UnsupportedSettingWarning',
                                    ],
                                    'type': 'string',
                                },
                                {
                                    'items': {
                                        'enum': [
                                            'ModelAPIError',
                                            'ModelHTTPError',
                                            'ModelRateLimitError',
                                            'ModelQuotaExceededError',
                                            'ModelUnavailableError',
                                            'ModelOverloadedError',
                                            'ModelServerError',
                                            'ModelConnectionError',
                                            'ModelTimeoutError',
                                            'ModelRequestRejectedError',
                                            'ModelContextWindowExceededError',
                                            'ModelAuthenticationError',
                                            'ModelNotFoundError',
                                            'ModelSchemaTooComplexError',
                                            'ModelFeatureUnsupportedError',
                                            'ModelRequestTimeout',
                                            'ModelEmptyResponseError',
                                            'ModelInvalidResponseError',
                                            'ContentFilterError',
                                            'OutputTokenLimitExceeded',
                                            'UnsupportedSettingWarning',
                                        ],
                                        'type': 'string',
                                    },
                                    'type': 'array',
                                },
                            ],
                            'title': 'Fallback On',
                        },
                        'sticky': {'title': 'Sticky', 'type': 'boolean'},
                        'passes': {'title': 'Passes', 'type': 'integer'},
                        'initial_delay': {'title': 'Initial Delay', 'type': 'number'},
                        'max_delay': {'title': 'Max Delay', 'type': 'number'},
                    },
                    'title': 'spec_params_ModelFromCredentials',
                    'type': 'object',
                },
                'spec_params_BatchModelRequests': {
                    'additionalProperties': False,
                    'properties': {
                        'max_requests': {'title': 'Max Requests', 'type': 'integer'},
                        'max_wait': {
                            'anyOf': [{'format': 'duration', 'type': 'string'}, {'type': 'number'}, {'type': 'null'}],
                            'title': 'Max Wait',
                        },
                        'max_resubmissions': {'title': 'Max Resubmissions', 'type': 'integer'},
                        'poll_interval': {
                            'anyOf': [{'format': 'duration', 'type': 'string'}, {'type': 'number'}],
                            'title': 'Poll Interval',
                        },
                        'max_poll_interval': {
                            'anyOf': [{'format': 'duration', 'type': 'string'}, {'type': 'number'}],
                            'title': 'Max Poll Interval',
                        },
                    },
                    'title': 'spec_params_BatchModelRequests',
                    'type': 'object',
                },
                'spec_params_FileUnderstanding': {
                    'additionalProperties': False,
                    'properties': {
                        'fallback_subagent_model': {
                            'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}],
                            'title': 'Fallback Subagent Model',
                        },
                        'instructions': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Instructions'},
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                    },
                    'required': ['fallback_subagent_model'],
                    'title': 'spec_params_FileUnderstanding',
                    'type': 'object',
                },
                'spec_params_Caching': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'retention': {
                            'anyOf': [{'type': 'boolean'}, {'enum': ['5m', '30m', '1h', '12h'], 'type': 'string'}],
                            'title': 'Retention',
                        },
                        'messages': {'title': 'Messages', 'type': 'boolean'},
                    },
                    'title': 'spec_params_Caching',
                    'type': 'object',
                },
                'spec_params_CompactionThreshold': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'fraction': {'anyOf': [{'type': 'number'}, {'type': 'null'}], 'title': 'Fraction'},
                        'tokens': {'anyOf': [{'type': 'integer'}, {'type': 'null'}], 'title': 'Tokens'},
                        'context_window': {'anyOf': [{'type': 'integer'}, {'type': 'null'}], 'title': 'Context Window'},
                    },
                    'title': 'spec_params_CompactionThreshold',
                    'type': 'object',
                },
                'spec_params_Citations': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                    },
                    'title': 'spec_params_Citations',
                    'type': 'object',
                },
                'spec_XSearch': {
                    'additionalProperties': False,
                    'properties': {'XSearch': {'$ref': '#/$defs/spec_params_XSearch'}},
                    'required': ['XSearch'],
                    'title': 'spec_XSearch',
                    'type': 'object',
                },
                'spec_params_ReinjectSystemPrompt': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'replace_existing': {'title': 'Replace Existing', 'type': 'boolean'},
                        'forward_foreign_prompts': {'title': 'Forward Foreign Prompts', 'type': 'boolean'},
                    },
                    'title': 'spec_params_ReinjectSystemPrompt',
                    'type': 'object',
                },
                'spec_params_Instrumentation': {
                    'additionalProperties': False,
                    'properties': {
                        'include_binary_content': {'title': 'Include Binary Content', 'type': 'boolean'},
                        'include_model_request_parameters': {
                            'title': 'Include Model Request Parameters',
                            'type': 'boolean',
                        },
                        'include_content': {'title': 'Include Content', 'type': 'boolean'},
                        'include_message_history': {'title': 'Include Message History', 'type': 'boolean'},
                        'version': {'enum': [2, 3, 4, 5, 6], 'title': 'Version', 'type': 'integer'},
                        'use_aggregated_usage_attribute_names': {
                            'title': 'Use Aggregated Usage Attribute Names',
                            'type': 'boolean',
                        },
                        'span_metadata_keys': {
                            'items': {'type': 'string'},
                            'title': 'Span Metadata Keys',
                            'type': 'array',
                        },
                    },
                    'title': 'spec_params_Instrumentation',
                    'type': 'object',
                },
                'spec_params_LocalWorkspace': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'working_dir': {
                            'anyOf': [{'type': 'string'}, {'format': 'path', 'type': 'string'}],
                            'title': 'Working Dir',
                        },
                        'read_only': {'title': 'Read Only', 'type': 'boolean'},
                        'authority': {
                            'anyOf': [
                                {'enum': ['operator', 'user', 'none'], 'type': 'string'},
                                {
                                    'additionalProperties': {'enum': ['operator', 'user', 'none'], 'type': 'string'},
                                    'type': 'object',
                                },
                            ],
                            'title': 'Authority',
                        },
                        'path_authority': {
                            'anyOf': [
                                {
                                    'additionalProperties': {'enum': ['operator', 'user', 'none'], 'type': 'string'},
                                    'type': 'object',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Path Authority',
                        },
                        'env': {
                            'anyOf': [{'additionalProperties': {'type': 'string'}, 'type': 'object'}, {'type': 'null'}],
                            'title': 'Env',
                        },
                    },
                    'required': ['working_dir'],
                    'title': 'spec_params_LocalWorkspace',
                    'type': 'object',
                },
                'spec_params_Thinking': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'effort': {
                            'anyOf': [
                                {'type': 'boolean'},
                                {'enum': ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'], 'type': 'string'},
                            ],
                            'title': 'Effort',
                        },
                        'summary': {'anyOf': [{'type': 'boolean'}, {'type': 'null'}], 'title': 'Summary'},
                    },
                    'title': 'spec_params_Thinking',
                    'type': 'object',
                },
                'spec_params_ModelFallback': {
                    'additionalProperties': False,
                    'properties': {
                        'models': {
                            'anyOf': [
                                {'$ref': '#/$defs/KnownModelName'},
                                {'type': 'string'},
                                {
                                    'items': {'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}]},
                                    'type': 'array',
                                },
                            ],
                            'title': 'Models',
                        },
                        'fallback_on': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'ModelAPIError',
                                        'ModelHTTPError',
                                        'ModelRateLimitError',
                                        'ModelQuotaExceededError',
                                        'ModelUnavailableError',
                                        'ModelOverloadedError',
                                        'ModelServerError',
                                        'ModelConnectionError',
                                        'ModelTimeoutError',
                                        'ModelRequestRejectedError',
                                        'ModelContextWindowExceededError',
                                        'ModelAuthenticationError',
                                        'ModelNotFoundError',
                                        'ModelSchemaTooComplexError',
                                        'ModelFeatureUnsupportedError',
                                        'ModelRequestTimeout',
                                        'ModelEmptyResponseError',
                                        'ModelInvalidResponseError',
                                        'ContentFilterError',
                                        'OutputTokenLimitExceeded',
                                        'UnsupportedSettingWarning',
                                    ],
                                    'type': 'string',
                                },
                                {
                                    'items': {
                                        'enum': [
                                            'ModelAPIError',
                                            'ModelHTTPError',
                                            'ModelRateLimitError',
                                            'ModelQuotaExceededError',
                                            'ModelUnavailableError',
                                            'ModelOverloadedError',
                                            'ModelServerError',
                                            'ModelConnectionError',
                                            'ModelTimeoutError',
                                            'ModelRequestRejectedError',
                                            'ModelContextWindowExceededError',
                                            'ModelAuthenticationError',
                                            'ModelNotFoundError',
                                            'ModelSchemaTooComplexError',
                                            'ModelFeatureUnsupportedError',
                                            'ModelRequestTimeout',
                                            'ModelEmptyResponseError',
                                            'ModelInvalidResponseError',
                                            'ContentFilterError',
                                            'OutputTokenLimitExceeded',
                                            'UnsupportedSettingWarning',
                                        ],
                                        'type': 'string',
                                    },
                                    'type': 'array',
                                },
                            ],
                            'title': 'Fallback On',
                        },
                        'sticky': {'title': 'Sticky', 'type': 'boolean'},
                        'passes': {'title': 'Passes', 'type': 'integer'},
                        'initial_delay': {'title': 'Initial Delay', 'type': 'number'},
                        'max_delay': {'title': 'Max Delay', 'type': 'number'},
                    },
                    'required': ['models'],
                    'title': 'spec_params_ModelFallback',
                    'type': 'object',
                },
                'spec_params_ModelInstructions': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'instructions': {
                            'additionalProperties': {'type': 'string'},
                            'title': 'Instructions',
                            'type': 'object',
                        },
                    },
                    'required': ['instructions'],
                    'title': 'spec_params_ModelInstructions',
                    'type': 'object',
                },
                'spec_params_NativeCompaction': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'focus_as_system_prompt': {'title': 'Focus As System Prompt', 'type': 'boolean'},
                    },
                    'title': 'spec_params_NativeCompaction',
                    'type': 'object',
                },
                'spec_params_ImageGeneration': {
                    'additionalProperties': False,
                    'properties': {
                        'native': {
                            'anyOf': [{'$ref': '#/$defs/ImageGenerationTool'}, {'type': 'boolean'}],
                            'title': 'Native',
                        },
                        'local': {
                            'anyOf': [{'const': False, 'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Local',
                        },
                        'fallback_subagent_model': {
                            'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}, {'type': 'null'}],
                            'title': 'Fallback Subagent Model',
                        },
                        'fallback_model': {
                            'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}, {'type': 'null'}],
                            'title': 'Fallback Model',
                        },
                        'fallback_image_model': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'title': 'Fallback Image Model',
                        },
                        'action': {
                            'anyOf': [{'enum': ['generate', 'edit', 'auto'], 'type': 'string'}, {'type': 'null'}],
                            'title': 'Action',
                        },
                        'background': {
                            'anyOf': [{'enum': ['transparent', 'opaque', 'auto'], 'type': 'string'}, {'type': 'null'}],
                            'title': 'Background',
                        },
                        'input_fidelity': {
                            'anyOf': [{'enum': ['high', 'low'], 'type': 'string'}, {'type': 'null'}],
                            'title': 'Input Fidelity',
                        },
                        'moderation': {
                            'anyOf': [{'enum': ['auto', 'low'], 'type': 'string'}, {'type': 'null'}],
                            'title': 'Moderation',
                        },
                        'image_model': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'gpt-image-2.6-flare',
                                        'gpt-image-2.6-sunburst',
                                        'gpt-image-2.5-flare',
                                        'gpt-image-2',
                                        'gpt-image-1.5',
                                        'gpt-image-1-mini',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'string'},
                                {'type': 'null'},
                            ],
                            'title': 'Image Model',
                        },
                        'output_compression': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'title': 'Output Compression',
                        },
                        'output_format': {
                            'anyOf': [{'enum': ['png', 'webp', 'jpeg'], 'type': 'string'}, {'type': 'null'}],
                            'title': 'Output Format',
                        },
                        'quality': {
                            'anyOf': [
                                {'enum': ['low', 'medium', 'high', 'xhigh', 'max', 'auto'], 'type': 'string'},
                                {'type': 'null'},
                            ],
                            'title': 'Quality',
                        },
                        'size': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'auto',
                                        '1024x1024',
                                        '1024x1536',
                                        '1536x1024',
                                        '512',
                                        '1K',
                                        '2K',
                                        '4K',
                                        '8K',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Size',
                        },
                        'dimensions': {
                            'anyOf': [
                                {
                                    'maxItems': 2,
                                    'minItems': 2,
                                    'prefixItems': [{'type': 'integer'}, {'type': 'integer'}],
                                    'type': 'array',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Dimensions',
                        },
                        'aspect_ratio': {
                            'anyOf': [
                                {
                                    'enum': [
                                        '1:1',
                                        '1:2',
                                        '1:4',
                                        '1:8',
                                        '2:1',
                                        '2:3',
                                        '3:2',
                                        '3:4',
                                        '4:1',
                                        '4:3',
                                        '4:5',
                                        '5:4',
                                        '8:1',
                                        '9:16',
                                        '9:19.5',
                                        '9:20',
                                        '16:9',
                                        '19.5:9',
                                        '20:9',
                                        '21:9',
                                    ],
                                    'type': 'string',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Aspect Ratio',
                        },
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                    },
                    'title': 'spec_params_ImageGeneration',
                    'type': 'object',
                },
                'spec_params_RaiseContentFilterError': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                    },
                    'title': 'spec_params_RaiseContentFilterError',
                    'type': 'object',
                },
                'spec_params_MCP': {
                    'additionalProperties': False,
                    'properties': {
                        'url': {'title': 'Url', 'type': 'string'},
                        'native': {
                            'anyOf': [{'$ref': '#/$defs/MCPServerTool'}, {'type': 'boolean'}],
                            'title': 'Native',
                        },
                        'local': {
                            'anyOf': [{'type': 'string'}, {'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Local',
                        },
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'authorization_token': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'title': 'Authorization Token',
                        },
                        'headers': {
                            'anyOf': [{'additionalProperties': {'type': 'string'}, 'type': 'object'}, {'type': 'null'}],
                            'title': 'Headers',
                        },
                        'allowed_tools': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Allowed Tools',
                        },
                        'tool_prefix': {
                            'anyOf': [{'type': 'string'}, {'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Tool Prefix',
                        },
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'include_instructions': {'title': 'Include Instructions', 'type': 'boolean'},
                        'include_skills': {
                            'anyOf': [{'type': 'boolean'}, {'$ref': '#/$defs/MCPSkillsOptions'}],
                            'title': 'Include Skills',
                        },
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                    },
                    'required': ['url'],
                    'title': 'spec_params_MCP',
                    'type': 'object',
                },
                'spec_params_RetryOnModelErrors': {
                    'additionalProperties': False,
                    'properties': {
                        'retry_on': {
                            'anyOf': [
                                {
                                    'enum': [
                                        'ModelAPIError',
                                        'ModelHTTPError',
                                        'ModelRateLimitError',
                                        'ModelQuotaExceededError',
                                        'ModelUnavailableError',
                                        'ModelOverloadedError',
                                        'ModelServerError',
                                        'ModelConnectionError',
                                        'ModelTimeoutError',
                                        'ModelRequestRejectedError',
                                        'ModelContextWindowExceededError',
                                        'ModelAuthenticationError',
                                        'ModelNotFoundError',
                                        'ModelSchemaTooComplexError',
                                        'ModelFeatureUnsupportedError',
                                        'ModelRequestTimeout',
                                        'ModelEmptyResponseError',
                                        'ModelInvalidResponseError',
                                        'ContentFilterError',
                                        'OutputTokenLimitExceeded',
                                    ],
                                    'type': 'string',
                                },
                                {
                                    'items': {
                                        'enum': [
                                            'ModelAPIError',
                                            'ModelHTTPError',
                                            'ModelRateLimitError',
                                            'ModelQuotaExceededError',
                                            'ModelUnavailableError',
                                            'ModelOverloadedError',
                                            'ModelServerError',
                                            'ModelConnectionError',
                                            'ModelTimeoutError',
                                            'ModelRequestRejectedError',
                                            'ModelContextWindowExceededError',
                                            'ModelAuthenticationError',
                                            'ModelNotFoundError',
                                            'ModelSchemaTooComplexError',
                                            'ModelFeatureUnsupportedError',
                                            'ModelRequestTimeout',
                                            'ModelEmptyResponseError',
                                            'ModelInvalidResponseError',
                                            'ContentFilterError',
                                            'OutputTokenLimitExceeded',
                                        ],
                                        'type': 'string',
                                    },
                                    'type': 'array',
                                },
                            ],
                            'title': 'Retry On',
                        },
                        'max_attempts': {'title': 'Max Attempts', 'type': 'integer'},
                        'initial_delay': {'title': 'Initial Delay', 'type': 'number'},
                        'max_delay': {'title': 'Max Delay', 'type': 'number'},
                    },
                    'title': 'spec_params_RetryOnModelErrors',
                    'type': 'object',
                },
                'spec_params_PrefixTools': {
                    'additionalProperties': False,
                    'properties': {
                        'prefix': {'title': 'Prefix', 'type': 'string'},
                        'capability': {
                            'anyOf': [
                                {'const': 'NativeTool', 'type': 'string'},
                                {'$ref': '#/$defs/short_spec_NativeTool'},
                                {'const': 'BatchModelRequests', 'type': 'string'},
                                {'$ref': '#/$defs/spec_BatchModelRequests'},
                                {'const': 'Caching', 'type': 'string'},
                                {'$ref': '#/$defs/spec_Caching'},
                                {'const': 'Citations', 'type': 'string'},
                                {'$ref': '#/$defs/spec_Citations'},
                                {'const': 'CompactionThreshold', 'type': 'string'},
                                {'$ref': '#/$defs/spec_CompactionThreshold'},
                                {'const': 'RaiseContentFilterError', 'type': 'string'},
                                {'$ref': '#/$defs/spec_RaiseContentFilterError'},
                                {'$ref': '#/$defs/short_spec_FileUnderstanding'},
                                {'$ref': '#/$defs/spec_FileUnderstanding'},
                                {'const': 'ImageGeneration', 'type': 'string'},
                                {'$ref': '#/$defs/spec_ImageGeneration'},
                                {'const': 'IncludeToolReturnSchemas', 'type': 'string'},
                                {'$ref': '#/$defs/spec_IncludeToolReturnSchemas'},
                                {'const': 'Instrumentation', 'type': 'string'},
                                {'$ref': '#/$defs/spec_Instrumentation'},
                                {'$ref': '#/$defs/short_spec_LocalWorkspace'},
                                {'$ref': '#/$defs/spec_LocalWorkspace'},
                                {'$ref': '#/$defs/short_spec_MCP'},
                                {'$ref': '#/$defs/spec_MCP'},
                                {'$ref': '#/$defs/short_spec_ModelFallback'},
                                {'$ref': '#/$defs/spec_ModelFallback'},
                                {'const': 'ModelFromCredentials', 'type': 'string'},
                                {'$ref': '#/$defs/spec_ModelFromCredentials'},
                                {'$ref': '#/$defs/short_spec_ModelInstructions'},
                                {'$ref': '#/$defs/spec_ModelInstructions'},
                                {'const': 'NativeCompaction', 'type': 'string'},
                                {'$ref': '#/$defs/spec_NativeCompaction'},
                                {'$ref': '#/$defs/spec_PrefixTools'},
                                {'const': 'ReinjectSystemPrompt', 'type': 'string'},
                                {'$ref': '#/$defs/spec_ReinjectSystemPrompt'},
                                {'const': 'RetryOnModelErrors', 'type': 'string'},
                                {'$ref': '#/$defs/spec_RetryOnModelErrors'},
                                {'const': 'SetToolMetadata', 'type': 'string'},
                                {'$ref': '#/$defs/short_spec_SetToolMetadata'},
                                {'const': 'Thinking', 'type': 'string'},
                                {'$ref': '#/$defs/spec_Thinking'},
                                {'const': 'ToolSearch', 'type': 'string'},
                                {'$ref': '#/$defs/spec_ToolSearch'},
                                {'const': 'WebFetch', 'type': 'string'},
                                {'$ref': '#/$defs/spec_WebFetch'},
                                {'const': 'WebSearch', 'type': 'string'},
                                {'$ref': '#/$defs/spec_WebSearch'},
                                {'$ref': '#/$defs/short_spec_WindowsWorkspace'},
                                {'$ref': '#/$defs/spec_WindowsWorkspace'},
                                {'const': 'XSearch', 'type': 'string'},
                                {'$ref': '#/$defs/spec_XSearch'},
                            ]
                        },
                    },
                    'required': ['prefix', 'capability'],
                    'title': 'spec_params_PrefixTools',
                    'type': 'object',
                },
                'spec_params_ToolSearch': {
                    'additionalProperties': False,
                    'properties': {
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'strategy': {
                            'anyOf': [
                                {'const': 'keywords', 'type': 'string'},
                                {'enum': ['bm25', 'regex'], 'type': 'string'},
                                {'type': 'null'},
                            ],
                            'title': 'Strategy',
                        },
                        'max_results': {'title': 'Max Results', 'type': 'integer'},
                        'tools': {
                            'anyOf': [
                                {'const': 'all', 'type': 'string'},
                                {'items': {'type': 'string'}, 'type': 'array'},
                                {'additionalProperties': True, 'type': 'object'},
                                {'type': 'null'},
                            ],
                            'title': 'Tools',
                        },
                        'tool_description': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'title': 'Tool Description',
                        },
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'parameter_description': {
                            'anyOf': [{'type': 'string'}, {'type': 'null'}],
                            'title': 'Parameter Description',
                        },
                    },
                    'title': 'spec_params_ToolSearch',
                    'type': 'object',
                },
                'spec_params_WebFetch': {
                    'additionalProperties': False,
                    'properties': {
                        'native': {
                            'anyOf': [{'$ref': '#/$defs/WebFetchTool'}, {'type': 'boolean'}],
                            'title': 'Native',
                        },
                        'local': {'anyOf': [{'type': 'boolean'}, {'type': 'null'}], 'title': 'Local'},
                        'allowed_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Allowed Domains',
                        },
                        'blocked_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Blocked Domains',
                        },
                        'max_uses': {'anyOf': [{'type': 'integer'}, {'type': 'null'}], 'title': 'Max Uses'},
                        'enable_citations': {
                            'anyOf': [{'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Enable Citations',
                        },
                        'max_content_tokens': {
                            'anyOf': [{'type': 'integer'}, {'type': 'null'}],
                            'title': 'Max Content Tokens',
                        },
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                    },
                    'title': 'spec_params_WebFetch',
                    'type': 'object',
                },
                'spec_params_WebSearch': {
                    'additionalProperties': False,
                    'properties': {
                        'native': {
                            'anyOf': [{'$ref': '#/$defs/WebSearchTool'}, {'type': 'boolean'}],
                            'title': 'Native',
                        },
                        'local': {
                            'anyOf': [{'const': 'duckduckgo', 'type': 'string'}, {'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Local',
                        },
                        'search_context_size': {
                            'anyOf': [{'enum': ['low', 'medium', 'high'], 'type': 'string'}, {'type': 'null'}],
                            'title': 'Search Context Size',
                        },
                        'user_location': {'anyOf': [{'$ref': '#/$defs/WebSearchUserLocation'}, {'type': 'null'}]},
                        'blocked_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Blocked Domains',
                        },
                        'allowed_domains': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Allowed Domains',
                        },
                        'max_uses': {'anyOf': [{'type': 'integer'}, {'type': 'null'}], 'title': 'Max Uses'},
                        'external_web_access': {
                            'anyOf': [{'type': 'boolean'}, {'type': 'null'}],
                            'title': 'External Web Access',
                        },
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                    },
                    'title': 'spec_params_WebSearch',
                    'type': 'object',
                },
                'spec_params_WindowsWorkspace': {
                    'additionalProperties': False,
                    'properties': {
                        'working_dir': {
                            'anyOf': [{'type': 'string'}, {'format': 'path', 'type': 'string'}],
                            'title': 'Working Dir',
                        },
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                        'read_only': {'title': 'Read Only', 'type': 'boolean'},
                        'authority': {
                            'anyOf': [
                                {'enum': ['operator', 'user', 'none'], 'type': 'string'},
                                {
                                    'additionalProperties': {'enum': ['operator', 'user', 'none'], 'type': 'string'},
                                    'type': 'object',
                                },
                            ],
                            'title': 'Authority',
                        },
                        'path_authority': {
                            'anyOf': [
                                {
                                    'additionalProperties': {'enum': ['operator', 'user', 'none'], 'type': 'string'},
                                    'type': 'object',
                                },
                                {'type': 'null'},
                            ],
                            'title': 'Path Authority',
                        },
                        'env': {
                            'anyOf': [{'additionalProperties': {'type': 'string'}, 'type': 'object'}, {'type': 'null'}],
                            'title': 'Env',
                        },
                    },
                    'required': ['working_dir'],
                    'title': 'spec_params_WindowsWorkspace',
                    'type': 'object',
                },
                'spec_params_XSearch': {
                    'additionalProperties': False,
                    'properties': {
                        'native': {'anyOf': [{'$ref': '#/$defs/XSearchTool'}, {'type': 'boolean'}], 'title': 'Native'},
                        'local': {'anyOf': [{'const': False, 'type': 'boolean'}, {'type': 'null'}], 'title': 'Local'},
                        'fallback_subagent_model': {
                            'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}, {'type': 'null'}],
                            'title': 'Fallback Subagent Model',
                        },
                        'fallback_model': {
                            'anyOf': [{'$ref': '#/$defs/KnownModelName'}, {'type': 'string'}, {'type': 'null'}],
                            'title': 'Fallback Model',
                        },
                        'allowed_x_handles': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Allowed X Handles',
                        },
                        'excluded_x_handles': {
                            'anyOf': [{'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                            'title': 'Excluded X Handles',
                        },
                        'from_date': {
                            'anyOf': [{'format': 'date-time', 'type': 'string'}, {'type': 'null'}],
                            'title': 'From Date',
                        },
                        'to_date': {
                            'anyOf': [{'format': 'date-time', 'type': 'string'}, {'type': 'null'}],
                            'title': 'To Date',
                        },
                        'enable_image_understanding': {
                            'anyOf': [{'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Enable Image Understanding',
                        },
                        'enable_video_understanding': {
                            'anyOf': [{'type': 'boolean'}, {'type': 'null'}],
                            'title': 'Enable Video Understanding',
                        },
                        'include_output': {'anyOf': [{'type': 'boolean'}, {'type': 'null'}], 'title': 'Include Output'},
                        'id': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Id'},
                        'description': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'title': 'Description'},
                        'defer_loading': {'title': 'Defer Loading', 'type': 'boolean'},
                    },
                    'title': 'spec_params_XSearch',
                    'type': 'object',
                },
            },
            'additionalProperties': False,
            'properties': {
                'model': {
                    'anyOf': [{'type': 'string'}, {'$ref': '#/$defs/ModelSpec'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Model',
                },
                'name': {'anyOf': [{'type': 'string'}, {'type': 'null'}], 'default': None, 'title': 'Name'},
                'description': {
                    'anyOf': [{'type': 'string'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Description',
                },
                'instructions': {
                    'anyOf': [{'type': 'string'}, {'items': {'type': 'string'}, 'type': 'array'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Instructions',
                },
                'deps_schema': {
                    'anyOf': [{'additionalProperties': True, 'type': 'object'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Deps Schema',
                },
                'output_schema': {
                    'anyOf': [{'additionalProperties': True, 'type': 'object'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Output Schema',
                },
                'model_settings': {'anyOf': [{'$ref': '#/$defs/ModelSettings'}, {'type': 'null'}], 'default': None},
                'retries': {
                    'anyOf': [{'type': 'integer'}, {'$ref': '#/$defs/AgentRetries'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Retries',
                },
                'end_strategy': {
                    'default': 'graceful',
                    'enum': ['early', 'graceful', 'exhaustive'],
                    'title': 'End Strategy',
                    'type': 'string',
                },
                'tool_timeout': {
                    'anyOf': [{'type': 'number'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Tool Timeout',
                },
                'metadata': {
                    'anyOf': [{'additionalProperties': True, 'type': 'object'}, {'type': 'null'}],
                    'default': None,
                    'title': 'Metadata',
                },
                'capabilities': {
                    'default': [],
                    'items': {
                        'anyOf': [
                            {'const': 'NativeTool', 'type': 'string'},
                            {'$ref': '#/$defs/short_spec_NativeTool'},
                            {'const': 'BatchModelRequests', 'type': 'string'},
                            {'$ref': '#/$defs/spec_BatchModelRequests'},
                            {'const': 'Caching', 'type': 'string'},
                            {'$ref': '#/$defs/spec_Caching'},
                            {'const': 'Citations', 'type': 'string'},
                            {'$ref': '#/$defs/spec_Citations'},
                            {'const': 'CompactionThreshold', 'type': 'string'},
                            {'$ref': '#/$defs/spec_CompactionThreshold'},
                            {'const': 'RaiseContentFilterError', 'type': 'string'},
                            {'$ref': '#/$defs/spec_RaiseContentFilterError'},
                            {'$ref': '#/$defs/short_spec_FileUnderstanding'},
                            {'$ref': '#/$defs/spec_FileUnderstanding'},
                            {'const': 'ImageGeneration', 'type': 'string'},
                            {'$ref': '#/$defs/spec_ImageGeneration'},
                            {'const': 'IncludeToolReturnSchemas', 'type': 'string'},
                            {'$ref': '#/$defs/spec_IncludeToolReturnSchemas'},
                            {'const': 'Instrumentation', 'type': 'string'},
                            {'$ref': '#/$defs/spec_Instrumentation'},
                            {'$ref': '#/$defs/short_spec_LocalWorkspace'},
                            {'$ref': '#/$defs/spec_LocalWorkspace'},
                            {'$ref': '#/$defs/short_spec_MCP'},
                            {'$ref': '#/$defs/spec_MCP'},
                            {'$ref': '#/$defs/short_spec_ModelFallback'},
                            {'$ref': '#/$defs/spec_ModelFallback'},
                            {'const': 'ModelFromCredentials', 'type': 'string'},
                            {'$ref': '#/$defs/spec_ModelFromCredentials'},
                            {'$ref': '#/$defs/short_spec_ModelInstructions'},
                            {'$ref': '#/$defs/spec_ModelInstructions'},
                            {'const': 'NativeCompaction', 'type': 'string'},
                            {'$ref': '#/$defs/spec_NativeCompaction'},
                            {'$ref': '#/$defs/spec_PrefixTools'},
                            {'const': 'ReinjectSystemPrompt', 'type': 'string'},
                            {'$ref': '#/$defs/spec_ReinjectSystemPrompt'},
                            {'const': 'RetryOnModelErrors', 'type': 'string'},
                            {'$ref': '#/$defs/spec_RetryOnModelErrors'},
                            {'const': 'SetToolMetadata', 'type': 'string'},
                            {'$ref': '#/$defs/short_spec_SetToolMetadata'},
                            {'const': 'Thinking', 'type': 'string'},
                            {'$ref': '#/$defs/spec_Thinking'},
                            {'const': 'ToolSearch', 'type': 'string'},
                            {'$ref': '#/$defs/spec_ToolSearch'},
                            {'const': 'WebFetch', 'type': 'string'},
                            {'$ref': '#/$defs/spec_WebFetch'},
                            {'const': 'WebSearch', 'type': 'string'},
                            {'$ref': '#/$defs/spec_WebSearch'},
                            {'$ref': '#/$defs/short_spec_WindowsWorkspace'},
                            {'$ref': '#/$defs/spec_WindowsWorkspace'},
                            {'const': 'XSearch', 'type': 'string'},
                            {'$ref': '#/$defs/spec_XSearch'},
                        ]
                    },
                    'title': 'Capabilities',
                    'type': 'array',
                },
                '$schema': {'type': 'string'},
            },
            'title': 'AgentSpec',
            'type': 'object',
        }
    )


def test_model_json_schema_with_custom_capabilities():
    schema = AgentSpec.model_json_schema_with_capabilities(
        custom_capability_types=[CustomCapability],
    )

    any_of = schema['properties']['capabilities']['items']['anyOf']

    capability_names: set[str] = set()
    for entry in any_of:
        if 'const' in entry:
            capability_names.add(entry['const'])
        elif '$ref' in entry:  # pragma: no branch
            ref = entry['$ref']
            ref_name = ref.rsplit('/', 1)[-1]
            for prefix in ('spec_', 'short_spec_'):
                if ref_name.startswith(prefix):
                    capability_names.add(ref_name[len(prefix) :])

    assert 'CustomCapability' in capability_names
    # Default capabilities should still be present
    assert 'WebSearch' in capability_names


def test_model_json_schema_filters_non_serializable_params():
    """Custom capabilities with non-serializable __init__ params get filtered in schema."""
    schema = AgentSpec.model_json_schema_with_capabilities(
        custom_capability_types=[CapabilityWithCallbackParam],
    )
    any_of = schema['properties']['capabilities']['items']['anyOf']

    # String form: all remaining params are optional
    has_string_form = any(e.get('const') == 'CapabilityWithCallbackParam' for e in any_of)
    assert has_string_form

    # Long form: max_retries and verbose survive; on_error (purely Callable) is filtered out
    spec_ref = next(
        (e for e in any_of if '$ref' in e and 'spec_CapabilityWithCallbackParam' in e['$ref']),
        None,
    )
    assert spec_ref is not None
    params_def = schema['$defs']['spec_params_CapabilityWithCallbackParam']
    assert 'max_retries' in params_def['properties']
    assert 'verbose' in params_def['properties']
    # on_error should not appear — purely Callable, entirely filtered out
    assert 'on_error' not in params_def['properties']
    # hooks should not appear — union of only non-serializable types, entirely filtered out
    assert 'hooks' not in params_def['properties']
    # verbose should be boolean only (Callable member was stripped from the union)
    assert params_def['properties']['verbose'] == {'title': 'Verbose', 'type': 'boolean'}


def test_agent_spec_schema_field_parity():
    """Ensure the schema model's fields stay in sync with AgentSpec."""
    schema = AgentSpec.model_json_schema_with_capabilities()
    schema_fields = set(schema['properties'].keys())

    # Map AgentSpec field names to their JSON schema names (using aliases)
    spec_fields: set[str] = set()
    for name, field_info in AgentSpec.model_fields.items():
        alias = field_info.alias
        spec_fields.add(alias if isinstance(alias, str) else name)

    assert schema_fields == spec_fields


def test_native_tools_param_wrapped_as_capabilities():
    """`Agent(capabilities=[NativeTool(...)])` produces NativeTool capabilities."""
    agent = Agent('test', capabilities=[NativeTool(WebSearchTool()), NativeTool(CodeExecutionTool())])
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    builtin_caps = [c for c in children if isinstance(c, NativeToolCap)]
    assert len(builtin_caps) == 2
    assert isinstance(builtin_caps[0].tool, WebSearchTool)
    assert isinstance(builtin_caps[1].tool, CodeExecutionTool)
    # Also available via _cap_native_tools (ToolSearchTool is auto-injected).
    cap_tools = [t for t in agent._cap_native_tools if not isinstance(t, ToolSearchTool)]  # pyright: ignore[reportPrivateUsage]
    assert len(cap_tools) == 2


def test_agent_from_spec_builtin_tool_explicit_form():
    """NativeTool spec supports the explicit {tool: ...} form."""
    agent = Agent.from_spec(
        {
            'model': 'test',
            'capabilities': [
                {'NativeTool': {'tool': {'kind': 'code_execution'}}},
            ],
        }
    )
    children = agent._root_capability.capabilities  # pyright: ignore[reportPrivateUsage]
    builtin_caps = [c for c in children if isinstance(c, NativeToolCap)]
    assert len(builtin_caps) == 1
    assert isinstance(builtin_caps[0].tool, CodeExecutionTool)


@pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
@pytest.mark.parametrize(
    ('arguments', 'tool'),
    [
        pytest.param({'kind': 'code_execution'}, CodeExecutionTool(), id='code-execution'),
        pytest.param({'kind': 'web_search'}, WebSearchTool(), id='web-search'),
        pytest.param(
            {'kind': 'web_search', 'search_context_size': 'high'},
            WebSearchTool(search_context_size='high'),
            id='web-search-with-options',
        ),
    ],
)
def test_native_tool_flat_form_schema(arguments: dict[str, str], tool: AbstractNativeTool):
    """The schema accepts each `NativeTool` flat form, which loads as the tool its `kind` names."""
    spec = {'model': 'test', 'capabilities': [{'NativeTool': arguments}]}
    schema = AgentSpec.model_json_schema_with_capabilities()
    assert list(validator_for(schema)(schema).iter_errors(spec)) == []
    capabilities = Agent.from_spec(spec).root_capability.capabilities
    assert [c.tool for c in capabilities if isinstance(c, NativeToolCap)] == [tool]


@pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
def test_native_tool_flat_form_schema_requires_kind():
    """The schema rejects a `NativeTool` flat form without `kind`, which loads as no native tool."""
    spec = {'model': 'test', 'capabilities': [{'NativeTool': {'search_context_size': 'high'}}]}
    schema = AgentSpec.model_json_schema_with_capabilities()
    assert list(validator_for(schema)(schema).iter_errors(spec))
    with pytest.raises(ValueError, match="Failed to instantiate capability 'NativeTool'"):
        Agent.from_spec(spec)


@pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
@pytest.mark.usefixtures('restore_native_tool_types')
def test_native_tool_flat_form_schema_custom_kind():
    """A native tool type defined after import is in the schema, and its flat form loads as that type."""

    @dataclass(kw_only=True)
    class WidgetTool(AbstractNativeTool):
        kind: str = 'widget'
        size: int = 0

    spec = {'model': 'test', 'capabilities': [{'NativeTool': {'kind': 'widget', 'size': 3}}]}
    schema = AgentSpec.model_json_schema_with_capabilities()
    assert list(validator_for(schema)(schema).iter_errors(spec)) == []
    capabilities = Agent.from_spec(spec).root_capability.capabilities
    assert [c.tool for c in capabilities if isinstance(c, NativeToolCap)] == [WidgetTool(size=3)]


@pytest.mark.skipif(not jsonschema_imports_successful(), reason='jsonschema not installed')
@pytest.mark.usefixtures('restore_native_tool_types')
def test_native_tool_flat_form_schema_subclass_keeping_a_built_in_kind():
    """A subclass that keeps a built-in `kind` replaces that tool in the schema and the loader, so its fields load."""

    @dataclass(kw_only=True)
    class RegionalWebSearchTool(WebSearchTool):
        region: str = 'eu'

    spec = {'model': 'test', 'capabilities': [{'NativeTool': {'kind': 'web_search', 'region': 'us'}}]}
    schema = AgentSpec.model_json_schema_with_capabilities()
    assert list(validator_for(schema)(schema).iter_errors(spec)) == []
    capabilities = Agent.from_spec(spec).root_capability.capabilities
    assert [c.tool for c in capabilities if isinstance(c, NativeToolCap)] == [RegionalWebSearchTool(region='us')]


@pytest.mark.usefixtures('native_tool_type_without_schema')
def test_native_tool_flat_form_loads_built_in_tools_beside_a_type_without_a_schema():
    """A registered native tool type pydantic can't build a schema for leaves the built-in flat forms loading."""
    spec = {'model': 'test', 'capabilities': [{'NativeTool': {'kind': 'web_search'}}]}
    capabilities = Agent.from_spec(spec).root_capability.capabilities
    assert [c.tool for c in capabilities if isinstance(c, NativeToolCap)] == [WebSearchTool()]


def test_slotted_native_tool_class(tmp_path: Path):
    """`@dataclass(slots=True)` recreates the class; the recreated class registers and loads under its kind."""
    with patch.dict(NATIVE_TOOL_TYPES):

        @dataclass(kw_only=True, slots=True)
        class SlottedTool(AbstractNativeTool):
            kind: str = 'slotted'
            size: int = 0

        @dataclass(kw_only=True)
        class FieldDefaultTool(AbstractNativeTool):
            kind: str = field(default='field_default')

        assert NATIVE_TOOL_TYPES['slotted'] is SlottedTool
        adapter = TypeAdapter[AbstractNativeTool](AbstractNativeTool)
        tool = SlottedTool(size=1)
        assert adapter.validate_python(tool) == tool
        assert adapter.validate_json(adapter.dump_json(tool)) == tool
        assert adapter.validate_python({'kind': 'field_default'}) == FieldDefaultTool()
        AgentSpec(model='test').to_file(tmp_path / 'agent.yaml')


def test_save_schema(tmp_path: str):
    schema_path = Path(tmp_path) / 'agent_spec.schema.json'
    AgentSpec._save_schema(schema_path)  # pyright: ignore[reportPrivateUsage]

    assert schema_path.exists()
    import json

    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    assert schema['type'] == 'object'
    assert 'model' in schema['properties']
    assert 'capabilities' in schema['properties']

    # Calling again should not rewrite if content matches
    mtime = schema_path.stat().st_mtime
    AgentSpec._save_schema(schema_path)  # pyright: ignore[reportPrivateUsage]
    assert schema_path.stat().st_mtime == mtime


def test_from_file_yaml(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec_path.write_text('model: test\nname: my-agent\ninstructions: Be helpful\n', encoding='utf-8')
    spec = AgentSpec.from_file(spec_path)
    assert spec.model == 'test'
    assert spec.name == 'my-agent'
    assert spec.instructions == 'Be helpful'


def test_from_file_json(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.json'
    spec_path.write_text('{"model": "test", "name": "my-agent"}', encoding='utf-8')
    spec = AgentSpec.from_file(spec_path)
    assert spec.model == 'test'
    assert spec.name == 'my-agent'


def test_from_file_json_with_utf8_bom(tmp_path: Path):
    spec_path = tmp_path / 'agent.json'
    spec_path.write_text('{"model": "test", "name": "café"}', encoding='utf-8-sig')
    spec = AgentSpec.from_file(spec_path)
    assert spec.name == 'café'


@pytest.mark.parametrize('content', [b'\xef', b'\xef\xbb'])
def test_from_file_truncated_utf8_bom_raises(tmp_path: Path, content: bytes):
    """A file holding only part of a byte order mark is not valid UTF-8."""
    spec_path = tmp_path / 'agent.json'
    spec_path.write_bytes(content)
    with pytest.raises(UnicodeDecodeError):
        AgentSpec.from_file(spec_path)


def test_from_file_with_schema_field(tmp_path: str):
    """$schema field in the file should be accepted and not cause validation errors."""
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec_path.write_text('model: test\n', encoding='utf-8')

    # YAML with $schema comment (ignored by yaml parser)
    spec_with_schema = Path(tmp_path) / 'agent_with_schema.json'
    spec_with_schema.write_text('{"$schema": "./agent_schema.json", "model": "test"}', encoding='utf-8')
    spec = AgentSpec.from_file(spec_with_schema)
    assert spec.model == 'test'
    assert spec.json_schema_path == './agent_schema.json'


def test_from_file_empty_yaml_raises_user_error(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec_path.write_text('', encoding='utf-8')

    with pytest.raises(UserError, match='Agent spec must parse to an object, got NoneType'):
        AgentSpec.from_file(spec_path)


def test_from_file_json_array_raises_user_error(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.json'
    spec_path.write_text('[{"model": "test"}]', encoding='utf-8')

    with pytest.raises(UserError, match='Agent spec must parse to an object, got list'):
        AgentSpec.from_file(spec_path)


def test_agent_from_file_yaml(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec_path.write_text('model: test\nname: my-agent\ninstructions: Be helpful\n', encoding='utf-8')
    agent = Agent.from_file(spec_path)
    assert agent.name == 'my-agent'
    assert 'Be helpful' in [sourced.instruction for sourced in agent._instructions]  # pyright: ignore[reportPrivateUsage]


def test_agent_from_file_json(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.json'
    spec_path.write_text('{"model": "test", "name": "json-agent"}', encoding='utf-8')
    agent = Agent.from_file(spec_path)
    assert agent.name == 'json-agent'


def test_agent_from_file_with_overrides(tmp_path: str):
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec_path.write_text('model: test\nname: spec-name\nretries: 5\n', encoding='utf-8')
    agent = Agent.from_file(spec_path, name='override-name', retries=2)
    assert agent.name == 'override-name'
    assert agent._max_tool_retries == 2  # pyright: ignore[reportPrivateUsage]


def test_to_file_yaml(tmp_path: str):
    spec = AgentSpec(model='test', name='my-agent', instructions='Be helpful')
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec.to_file(spec_path)

    content = spec_path.read_text(encoding='utf-8')
    # Should start with yaml-language-server schema comment
    assert content.startswith('# yaml-language-server: $schema=')
    assert 'model: test' in content
    assert 'name: my-agent' in content

    # Schema file should be generated
    schema_path = Path(tmp_path) / 'agent_schema.json'
    assert schema_path.exists()


def test_to_file_json(tmp_path: str):
    import json

    spec = AgentSpec(model='test', name='my-agent')
    spec_path = Path(tmp_path) / 'agent.json'
    spec.to_file(spec_path)

    data = json.loads(spec_path.read_text(encoding='utf-8'))
    assert data['$schema'] == 'agent_schema.json'
    assert data['model'] == 'test'
    assert data['name'] == 'my-agent'

    # Schema file should be generated
    schema_path = Path(tmp_path) / 'agent_schema.json'
    assert schema_path.exists()


def test_to_file_json_with_absolute_schema_path(tmp_path: Path):
    import json

    spec = AgentSpec(model='test', name='my-agent')
    spec_path = Path(tmp_path) / 'agent.json'
    schema_path = Path(tmp_path) / 'agent_schema.json'

    spec.to_file(spec_path, schema_path=schema_path)

    data = json.loads(spec_path.read_text(encoding='utf-8'))
    assert data['$schema'] == 'agent_schema.json'
    assert schema_path.exists()


def test_to_file_yaml_with_absolute_schema_path(tmp_path: Path):
    spec = AgentSpec(model='test', name='my-agent')
    spec_path = Path(tmp_path) / 'agent.yaml'
    schema_path = Path(tmp_path) / 'agent_schema.json'

    spec.to_file(spec_path, schema_path=schema_path)

    content = spec_path.read_text(encoding='utf-8')
    assert content.startswith('# yaml-language-server: $schema=agent_schema.json')
    assert schema_path.exists()


def test_to_file_json_with_external_absolute_schema_path(tmp_path: Path):
    import json

    spec = AgentSpec(model='test', name='my-agent')
    spec_dir = tmp_path / 'specs'
    schema_dir = tmp_path / 'schemas'
    spec_dir.mkdir()
    schema_dir.mkdir()
    spec_path = spec_dir / 'agent.json'
    schema_path = schema_dir / 'agent_schema.json'

    spec.to_file(spec_path, schema_path=schema_path)

    data = json.loads(spec_path.read_text(encoding='utf-8'))
    assert data['$schema'] == str(schema_path)
    assert schema_path.exists()


def test_to_file_no_schema(tmp_path: str):
    spec = AgentSpec(model='test')
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec.to_file(spec_path, schema_path=None)

    content = spec_path.read_text(encoding='utf-8')
    assert '# yaml-language-server' not in content

    # No schema file should be generated
    schema_path = Path(tmp_path) / 'agent_schema.json'
    assert not schema_path.exists()


def test_to_file_roundtrip_yaml(tmp_path: str):
    spec = AgentSpec(model='test', name='roundtrip', instructions=['Be helpful', 'Be concise'])
    spec_path = Path(tmp_path) / 'agent.yaml'
    spec.to_file(spec_path)

    loaded = AgentSpec.from_file(spec_path)
    assert loaded.model == 'test'
    assert loaded.name == 'roundtrip'
    assert loaded.instructions == ['Be helpful', 'Be concise']


def test_to_file_roundtrip_json(tmp_path: str):
    spec = AgentSpec(model='test', name='roundtrip', retries={'tools': 3})
    spec_path = Path(tmp_path) / 'agent.json'
    spec.to_file(spec_path)

    loaded = AgentSpec.from_file(spec_path)
    assert loaded.model == 'test'
    assert loaded.name == 'roundtrip'
    assert loaded.retries == {'tools': 3}


async def test_capability_returning_toolset_func():
    """Test that a capability returning a ToolsetFunc works with an agent."""
    agent = Agent(
        TestModel(),
        capabilities=[ToolsetFuncCapability()],
    )
    result = await agent.run('Greet Alice')

    tool_calls = list(iter_message_parts(result.all_messages(), ModelResponse, ToolCallPart))
    assert len(tool_calls) == 1
    assert tool_calls[0].tool_name == 'greet'

    tool_returns = list(iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart))
    assert len(tool_returns) == 1
    assert isinstance(tool_returns[0].content, str)
    assert tool_returns[0].content.startswith('Hello, ')


def test_infer_fmt_explicit():
    """_infer_fmt returns the explicit fmt when provided."""
    from pydantic_ai.agent.spec import _infer_fmt  # pyright: ignore[reportPrivateUsage]

    assert _infer_fmt(Path('agent.txt'), 'json') == 'json'
    assert _infer_fmt(Path('agent.txt'), 'yaml') == 'yaml'


def test_infer_fmt_unknown_extension():
    """_infer_fmt raises ValueError for unknown extension without explicit fmt."""
    from pydantic_ai.agent.spec import _infer_fmt  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(ValueError, match=re.escape("Could not infer format for filename 'agent.txt'")):
        _infer_fmt(Path('agent.txt'), None)


def test_invalid_custom_capability_type():
    """Passing a non-AbstractCapability subclass to model_json_schema_with_capabilities raises ValueError."""
    with pytest.raises(ValueError, match='must be subclasses of AbstractCapability'):
        AgentSpec.model_json_schema_with_capabilities(
            custom_capability_types=[str],  # type: ignore[list-item]
        )


def test_to_file_with_path_schema_path(tmp_path: str):
    """to_file works when schema_path is passed as a relative Path (not str), triggering the non-str branch."""
    spec = AgentSpec(model='test', name='path-schema')
    spec_path = Path(tmp_path) / 'agent.yaml'
    # Pass a relative Path (not str) to exercise the isinstance(schema_path, str) == False branch
    schema_path = Path('custom_schema.json')
    spec.to_file(spec_path, schema_path=schema_path)

    resolved_schema = Path(tmp_path) / 'custom_schema.json'
    assert resolved_schema.exists()
    content = spec_path.read_text(encoding='utf-8')
    assert 'model: test' in content


# --- from_spec error cases ---


def test_from_spec_without_model_defers_error_until_run():
    """from_spec() without a model defers the UserError until run time."""
    agent = Agent.from_spec({'instructions': 'hello'})
    assert agent.model is None

    with pytest.raises(UserError, match='`model` must either be set on the agent or included when calling it'):
        agent.run_sync('hello')


def test_from_spec_without_model_runs_with_model_argument():
    """A model omitted from the spec can be supplied when running the agent."""
    agent = Agent.from_spec({'instructions': 'hello'})

    result = agent.run_sync('hello', model=TestModel(custom_output_text='runtime model'))

    assert result.output == 'runtime model'


def test_from_file_without_model(tmp_path: Path):
    """from_file() constructs an agent from a spec that names no model."""
    spec_path = tmp_path / 'agent.yaml'
    spec_path.write_text('instructions: hello\n', encoding='utf-8')

    agent = Agent.from_file(spec_path)

    assert agent.model is None


# --- run() with spec: additional merge scenarios ---


class TestRunWithSpecAdditional:
    async def test_run_with_spec_and_run_instructions_merged(self):
        """When run() passes both instructions and spec instructions, they merge, the run's first."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            instructions = next(
                (m.instructions for m in messages if isinstance(m, ModelRequest) and m.instructions), None
            )
            return make_text_response(f'instructions: {instructions}')

        agent = Agent(FunctionModel(model_fn))

        result = await agent.run(
            'hello',
            spec={'instructions': 'spec instructions'},
            instructions='run instructions',
        )
        assert result.output == 'instructions: run instructions\n\nspec instructions'

    async def test_run_with_spec_metadata_only(self):
        """Spec metadata is used when run() doesn't pass metadata."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return make_text_response('ok')

        agent = Agent(FunctionModel(model_fn))

        result = await agent.run('hello', spec={'metadata': {'from': 'spec'}})
        assert result.metadata == {'from': 'spec'}

    async def test_run_with_spec_metadata_callable_merged(self):
        """Callable metadata from run() merges with spec metadata."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return make_text_response('ok')

        agent = Agent(FunctionModel(model_fn))

        def dynamic_metadata(ctx: RunContext) -> dict[str, Any]:
            return {'dynamic': 'value'}

        result = await agent.run(
            'hello',
            spec={'metadata': {'spec_key': 'spec_val'}},
            metadata=dynamic_metadata,
        )
        assert result.metadata is not None
        assert result.metadata['spec_key'] == 'spec_val'
        assert result.metadata['dynamic'] == 'value'

    @pytest.mark.parametrize('stream', [False, True])
    async def test_run_with_spec_model_settings_callable_merged(self, stream: bool):
        """A run's callable `model_settings` merge over the spec's, above the agent's and its capabilities'.

        Not a VCR test: the settings handed to the model are asserted directly, which a cassette wouldn't check.
        """
        sent: list[_ModelSettings | None] = []
        seen: list[dict[str, object]] = []

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(info.model_settings)
            return make_text_response('ok')

        async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
            sent.append(info.model_settings)
            yield 'ok'

        class CapabilitySettings(AbstractCapability):
            def get_model_settings(self) -> _ModelSettings:
                return _ModelSettings(temperature=0.2, top_p=0.2, presence_penalty=0.2)

        agent = Agent(
            FunctionModel(model_fn, stream_function=stream_fn),
            model_settings=_ModelSettings(temperature=0.1, top_p=0.1, seed=1),
            capabilities=[CapabilitySettings()],
        )
        returned = _ModelSettings(max_tokens=100, top_p=0.9)

        def dynamic_settings(ctx: RunContext) -> _ModelSettings:
            seen.append(dict(ctx.model_settings or {}))
            return returned

        spec_settings: dict[str, Any] = {'temperature': 0.5, 'top_p': 0.5, 'max_tokens': 50}
        spec = AgentSpec(model_settings=spec_settings)

        if stream:
            async with agent.run_stream('hello', spec=spec, model_settings=dynamic_settings) as result:
                await result.get_output()
        else:
            await agent.run('hello', spec=spec, model_settings=dynamic_settings)

        assert seen == [{'temperature': 0.5, 'top_p': 0.5, 'seed': 1, 'presence_penalty': 0.2, 'max_tokens': 50}]
        assert sent == [{'temperature': 0.5, 'top_p': 0.9, 'seed': 1, 'presence_penalty': 0.2, 'max_tokens': 100}]
        assert spec.model_settings == {'temperature': 0.5, 'top_p': 0.5, 'max_tokens': 50}
        assert returned == {'max_tokens': 100, 'top_p': 0.9}

    async def test_run_with_spec_model_settings_callable_per_step(self):
        """The run's callable is called once per step, may return `None`, and can't change the spec's settings.

        Not a VCR test: the calls to the callable and the settings handed to the model are asserted directly.
        """
        sent: list[_ModelSettings | None] = []
        steps: list[int] = []

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            sent.append(info.model_settings)
            if len(sent) == 1:
                return ModelResponse(parts=[ToolCallPart('noop', {})])
            return make_text_response('ok')

        agent = Agent(FunctionModel(model_fn))

        @agent.tool_plain
        def noop() -> str:
            return 'ok'

        def dynamic_settings(ctx: RunContext) -> _ModelSettings:
            steps.append(ctx.run_step)
            assert ctx.model_settings == {'max_tokens': 100}
            assert ctx.model_settings is not None
            ctx.model_settings['max_tokens'] = 1
            return None  # pyright: ignore[reportReturnType]

        spec = AgentSpec(model_settings={'max_tokens': 100})
        await agent.run('hello', spec=spec, model_settings=dynamic_settings)

        assert steps == [1, 2]
        assert sent == [{'max_tokens': 100}, {'max_tokens': 100}]
        assert spec.model_settings == {'max_tokens': 100}

    async def test_run_with_spec_model_settings_callable_error(self):
        """An error from the run's callable reaches the caller unchanged.

        Not a VCR test: the run fails before any model request.
        """
        agent = Agent(TestModel())
        error = ValueError('boom')

        def dynamic_settings(ctx: RunContext) -> _ModelSettings:
            raise error

        with pytest.raises(ValueError) as exc_info:
            await agent.run('hello', spec={'model_settings': {'max_tokens': 100}}, model_settings=dynamic_settings)
        assert exc_info.value is error

    @pytest.mark.parametrize('tool_choice', ['required', ['noop']])
    async def test_run_with_spec_tool_choice_and_callable_model_settings(self, tool_choice: str | list[str]):
        """A spec `tool_choice` that leaves no way to finish is rejected under a run's callable too.

        Not a VCR test: the run is rejected before any model request.
        """
        agent = Agent(TestModel())

        @agent.tool_plain
        def noop() -> str:
            return 'ok'  # pragma: no cover

        def dynamic_settings(ctx: RunContext) -> _ModelSettings:
            return _ModelSettings(tool_choice='auto')

        spec = {'model_settings': {'tool_choice': tool_choice}}
        with pytest.raises(UserError, match='tool_choice'):
            await agent.run('hello', spec=spec, model_settings=dynamic_settings)

        # `override(model_settings=...)` drops the spec's settings along with the run's.
        with agent.override(model_settings={'max_tokens': 100}):
            await agent.run('hello', spec=spec, model_settings=dynamic_settings)

    @pytest.mark.skipif(not openai_imports_successful(), reason='openai not installed')
    @pytest.mark.parametrize(
        ('broader', 'spec_settings', 'sent_effort', 'warned_source'),
        [
            # The spec's provider setting is narrower than the agent's `thinking`: it applies, without a warning.
            ('both', {'openai_reasoning_effort': 'medium'}, 'medium', None),
            # A broader provider setting beats the spec's `thinking`, and the warning says so.
            ('model', {'thinking': 'high'}, 'low', "the model's `settings`"),
            ('agent', {'thinking': 'high'}, 'low', "the agent's `model_settings`"),
        ],
    )
    async def test_run_with_spec_thinking_override_warning_under_callable_model_settings(
        self,
        allow_model_requests: None,
        broader: str,
        spec_settings: dict[str, Any],
        sent_effort: str,
        warned_source: str | None,
    ):
        """The `thinking` override warning sees the spec's settings under a run's callable.

        Not a VCR test: the warning and the reasoning effort sent are asserted directly.
        """
        sent: list[Any] = []

        def handler(request: httpx2.Request) -> httpx2.Response:
            sent.append(json.loads(request.content)['reasoning'])
            content = [{'type': 'output_text', 'text': 'ok', 'annotations': list[object]()}]
            message = {'type': 'message', 'id': 'msg_1', 'role': 'assistant', 'status': 'completed', 'content': content}
            return httpx2.Response(
                200,
                json={
                    'id': 'resp_1',
                    'object': 'response',
                    'created_at': 0,
                    'model': 'gpt-5.2',
                    'status': 'completed',
                    'output': [message],
                    'parallel_tool_calls': True,
                    'tool_choice': 'auto',
                    'tools': [],
                },
            )

        effort = OpenAIResponsesModelSettings(openai_reasoning_effort='low')
        model_settings = effort if broader in ('model', 'both') else None
        agent_settings = effort if broader == 'agent' else None
        if broader == 'both':
            agent_settings = _ModelSettings(thinking='high')

        def dynamic_settings(ctx: RunContext) -> _ModelSettings:
            return _ModelSettings(max_tokens=100)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http_client:
            provider = OpenAIProvider(api_key='mock-api-key', http_client=http_client)
            model = OpenAIResponsesModel('gpt-5.2', provider=provider, settings=model_settings)
            agent = Agent(model, model_settings=agent_settings)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                await agent.run('hello', spec={'model_settings': spec_settings}, model_settings=dynamic_settings)

        assert [reasoning['effort'] for reasoning in sent] == [sent_effort]
        messages = [str(w.message) for w in caught if 'takes precedence' in str(w.message)]
        if warned_source is None:
            assert messages == []
        else:
            assert messages == [
                f"`openai_reasoning_effort` from {warned_source} takes precedence over `thinking='high'` from the "
                "spec's `model_settings`. Set `openai_reasoning_effort` in the spec's `model_settings` instead of "
                f'`thinking`, or remove it from {warned_source}.'
            ]


# --- override() with spec: additional field tests ---


class TestOverrideWithSpecAdditional:
    async def test_override_with_spec_name(self):
        """Override with spec providing agent name; an explicit `name=` wins over the spec's."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return make_text_response('ok')

        agent = Agent(FunctionModel(model_fn), name='original')

        with agent.override(spec={'name': 'spec-name'}):
            assert agent.name == 'spec-name'
            result = await agent.run('hello')
        assert result.output == 'ok'
        assert agent.name == 'original'

        with agent.override(spec={'name': 'spec-name'}, name='explicit-name'):
            assert agent.name == 'explicit-name'

    async def test_override_with_spec_model(self):
        """Override with spec providing model; an explicit `model=` wins over the spec's."""
        agent = Agent('test', name='test-agent')

        with agent.override(spec={'model': 'test'}):
            result = await agent.run('hello')
        assert result.output == 'success (no tool calls)'

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return make_text_response('from explicit model')

        with agent.override(spec={'model': 'test'}, model=FunctionModel(model_fn)):
            result = await agent.run('hello')
        assert result.output == 'from explicit model'

    async def test_override_with_spec_model_settings(self):
        """Override with spec providing model_settings; an explicit `model_settings=` wins over the spec's."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            max_tokens = info.model_settings.get('max_tokens') if info.model_settings else None
            return make_text_response(f'max_tokens={max_tokens}')

        agent = Agent(FunctionModel(model_fn))

        with agent.override(spec={'model_settings': {'max_tokens': 42}}):
            result = await agent.run('hello')
        assert 'max_tokens=42' in result.output

        with agent.override(spec={'model_settings': {'max_tokens': 42}}, model_settings={'max_tokens': 7}):
            result = await agent.run('hello')
        assert 'max_tokens=7' in result.output

    async def test_override_with_spec_metadata(self):
        """Override with spec providing metadata; an explicit `metadata=` wins over the spec's."""

        def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return make_text_response('ok')

        agent = Agent(FunctionModel(model_fn))

        with agent.override(spec={'metadata': {'env': 'test'}}):
            result = await agent.run('hello')
        assert result.metadata == {'env': 'test'}

        with agent.override(spec={'metadata': {'env': 'test'}}, metadata={'env': 'explicit'}):
            result = await agent.run('hello')
        assert result.metadata == {'env': 'explicit'}


# --- Capability construction tests ---


def test_web_fetch_with_constraints():
    """WebFetch capability populates native tool with all constraint kwargs."""
    cap = WebFetch(
        local=True,
        allowed_domains=['example.com'],
        blocked_domains=['bad.com'],
        max_uses=5,
        enable_citations=True,
        max_content_tokens=1000,
    )
    builtin_tools = cap.get_native_tools()
    assert len(builtin_tools) == 1
    tool = builtin_tools[0]
    assert isinstance(tool, WebFetchTool)
    assert tool.allowed_domains == ['example.com']
    assert tool.blocked_domains == ['bad.com']
    assert tool.max_uses == 5
    assert tool.enable_citations is True
    assert tool.max_content_tokens == 1000
    # `max_uses` requires native support; domains are handled locally.
    assert cap._requires_native() is True  # pyright: ignore[reportPrivateUsage]


def test_web_fetch_unique_id():
    """WebFetch returns the correct native unique_id."""
    cap = WebFetch(local=True)
    assert cap._native_unique_id() == 'web_fetch'  # pyright: ignore[reportPrivateUsage]


def test_xsearch_unique_id():
    """XSearch returns the correct builtin unique_id."""
    cap = XSearch()
    assert cap._native_unique_id() == 'x_search'  # pyright: ignore[reportPrivateUsage]


def test_web_search_with_constraints():
    """WebSearch capability populates native tool with all constraint kwargs."""
    from pydantic_ai.native_tools import WebSearchUserLocation

    cap = WebSearch(
        local='duckduckgo',
        search_context_size='high',
        user_location=WebSearchUserLocation(city='NYC', country='US'),
        blocked_domains=['bad.com'],
        allowed_domains=['good.com'],
        max_uses=3,
        external_web_access=False,
    )
    builtin_tools = cap.get_native_tools()
    assert len(builtin_tools) == 1
    tool = builtin_tools[0]
    assert isinstance(tool, WebSearchTool)
    assert tool.search_context_size == 'high'
    assert tool.user_location is not None
    assert tool.blocked_domains == ['bad.com']
    assert tool.allowed_domains == ['good.com']
    assert tool.max_uses == 3
    assert tool.external_web_access is False
    assert cap._requires_native() is True  # pyright: ignore[reportPrivateUsage]


def test_web_search_external_access_constraint():
    """Disabling live access suppresses local fallback; allowing it does not."""
    without_access = WebSearch(local=_noop_greet, external_web_access=False)
    assert without_access._requires_native() is True  # pyright: ignore[reportPrivateUsage]
    assert without_access.get_toolset() is None

    with_access = WebSearch(local=_noop_greet, external_web_access=True)
    assert with_access._requires_native() is False  # pyright: ignore[reportPrivateUsage]
    assert with_access.get_toolset() is not None

    with pytest.raises(UserError, match='constraint fields require the native tool'):
        WebSearch(native=False, local=_noop_greet, external_web_access=False)


def test_web_search_duckduckgo_raises_without_extra(monkeypatch: pytest.MonkeyPatch):
    """WebSearch(local='duckduckgo') raises with install hint when [duckduckgo] extra is missing."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.common_tools.duckduckgo':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[duckduckgo\]'):
        WebSearch(local='duckduckgo')


def test_web_fetch_local_true_raises_without_extra(monkeypatch: pytest.MonkeyPatch):
    """WebFetch(local=True) raises with install hint when [web-fetch] extra is missing."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.common_tools.web_fetch':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[web-fetch\]'):
        WebFetch(local=True)


def test_mcp_default_local_only():
    """MCP(url=...) defaults to local-only via the MCP SDK — no native advertised."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    cap = MCP(url='http://example.com/mcp', id='my-mcp')
    assert cap.get_native_tools() == []
    assert cap.get_toolset() is not None


def test_mcp_native_true_default_construction():
    """MCP(url=..., native=True) constructs MCPServerTool with id from url."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    cap = MCP(url='http://example.com/mcp', id='my-mcp', native=True)
    native_tools = cap.get_native_tools()
    assert len(native_tools) == 1
    tool = native_tools[0]
    assert isinstance(tool, MCPServerTool)
    assert tool.url == 'http://example.com/mcp'
    assert tool.id == 'my-mcp'


def test_mcp_default_raises_user_error_when_mcp_extra_missing(monkeypatch: pytest.MonkeyPatch):
    """`MCP(url=...)` raises a `UserError` with install hint when the MCP extra is missing.

    MCP defaults to running the server locally, so the extra is required. To run without it,
    the user must opt into native-only (`native=True, local=False`).
    """
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.mcp':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[mcp\]'):
        MCP(url='http://example.com/mcp')


def test_mcp_native_only_constructs_without_mcp_extra():
    """`MCP(url=..., native=True, local=False)` constructs cleanly — local resolution is skipped."""
    # Note: no need to mock the import. `local=False` short-circuits before `_build_local()`,
    # so the test exercises the same path whether or not the MCP extra is installed.
    cap = MCP(url='http://example.com/mcp', native=True, local=False)
    assert cap.local is False
    assert len(cap.get_native_tools()) == 1


def test_mcp_local_true_raises_user_error_when_mcp_extra_missing(monkeypatch: pytest.MonkeyPatch):
    """`MCP(url=..., local=True)` raises a `UserError` with install hint when MCP extra is missing."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.mcp':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[mcp\]'):
        MCP(url='http://example.com/mcp', local=True, native=True)


def test_mcp_local_string_raises_user_error_when_mcp_extra_missing(monkeypatch: pytest.MonkeyPatch):
    """`MCP(url=..., local='https://override...')` raises a `UserError` when MCP extra is missing."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.mcp':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[mcp\]'):
        MCP(url='http://example.com/mcp', local='https://override.example.com/mcp', native=True)


def test_mcp_native_default_raises_user_error_when_mcp_extra_missing(monkeypatch: pytest.MonkeyPatch):
    """`MCP(url=..., native=True)` (default `local`) now raises when `[mcp]` is missing.

    Previously `_default_local` swallowed `ImportError` and returned None, so
    `MCP(url=..., native=True)` would silently work as native-only. Locking in the new
    construction-time error so users get a clear migration to `native=True, local=False`.
    """
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.mcp':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[mcp\]'):
        MCP(url='http://example.com/mcp', native=True)


def test_mcp_without_url_with_local_toolset():
    """`MCP(local=MCPToolset(...))` constructs without `url=` — the primary path for non-URL clients."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    from pydantic_ai.mcp import MCPToolset

    toolset = MCPToolset('http://example.com/mcp', include_instructions=True)
    cap = MCP(local=toolset)
    assert cap.url is None
    assert cap.local is toolset
    assert cap.get_native_tools() == []


def test_mcp_without_url_with_native_true_raises():
    """`MCP(native=True)` without `url=` raises — capability needs a URL to auto-construct an MCPServerTool."""
    with pytest.raises(UserError, match=r'MCP\(native=True\) requires `url=`'):
        MCP(native=True, local=False)


def test_mcp_without_url_with_explicit_native_instance():
    """`MCP(native=MCPServerTool(...))` constructs without capability `url=` — the instance carries the URL."""
    cap = MCP(
        native=MCPServerTool(id='my-mcp', url='http://example.com/mcp'),
        local=False,
    )
    assert cap.url is None
    natives = cap.get_native_tools()
    assert len(natives) == 1
    assert isinstance(natives[0], MCPServerTool)
    assert natives[0].url == 'http://example.com/mcp'


def test_mcp_without_url_local_true_raises():
    """`MCP(local=True)` without `url=` raises — no URL to derive the local transport from."""
    with pytest.raises(UserError, match=r'requires `url=`'):
        MCP(local=True)


def test_native_or_local_constraint_check_precedes_no_local_check():
    """`WebSearch(native=False, allowed_domains=...)` raises the constraint error, not the no-local error.

    Regression test for validation-order bug — the constraint case is unfixable by adding `local=`,
    so it must fire before the `requires an explicit local tool` check.
    """
    with pytest.raises(UserError, match='constraint fields require the native tool'):
        WebSearch(native=False, allowed_domains=['example.com'])


def test_web_search_local_string_strategy_silent():
    """WebSearch(local='duckduckgo') resolves silently to the DDG tool — no PydanticAIDeprecationWarning."""
    pytest.importorskip('duckduckgo_search', reason='duckduckgo extra not installed')
    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        cap = WebSearch(local='duckduckgo')
    assert cap.local is not None and cap.local is not False


def test_web_search_local_true_silent():
    """WebSearch(local=True) resolves silently to the default strategy (DDG)."""
    pytest.importorskip('duckduckgo_search', reason='duckduckgo extra not installed')
    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        cap = WebSearch(local=True)
    assert cap.local is not None and cap.local is not False


def test_web_fetch_local_true_silent():
    """WebFetch(local=True) resolves silently to the default markdownify-based tool."""
    pytest.importorskip('markdownify', reason='web-fetch extra not installed')
    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        cap = WebFetch(local=True)
    assert cap.local is not None and cap.local is not False


async def test_capability_web_fetch_local_excludes_script_and_style():
    pytest.importorskip('markdownify', reason='web-fetch extra not installed')
    response = httpx2.Response(
        200,
        text='<script>window.x = 1;</script><style>.a{color:red}</style><p>Text</p>',
        headers={'content-type': 'text/html'},
        request=httpx2.Request('GET', 'https://example.com'),
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            assert [tool.name for tool in info.function_tools] == ['web_fetch']
            return ModelResponse([ToolCallPart('web_fetch', {'url': 'https://example.com'})])
        return ModelResponse([TextPart('done')])

    agent = Agent(FunctionModel(model_fn), capabilities=[WebFetch(native=False, local=True)])
    with patch('pydantic_ai.common_tools.web_fetch.safe_download', new_callable=AsyncMock) as mock_download:
        mock_download.return_value = response
        result = await agent.run('Fetch the page')

    tool_returns = list(iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart))
    assert len(tool_returns) == 1
    assert tool_returns[0].content == {'url': 'https://example.com', 'title': '', 'content': 'Text'}


def test_mcp_local_true_silent_with_explicit_native():
    """MCP(url=..., local=True, native=True) resolves silently — no PydanticAIDeprecationWarning."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    with warnings.catch_warnings():
        warnings.simplefilter('error', PydanticAIDeprecationWarning)
        cap = MCP(url='http://example.com/mcp', local=True, native=True)
    assert cap.local is not None and cap.local is not False
    assert len(cap.get_native_tools()) == 1


def test_native_or_local_base_no_default_native():
    """NativeOrLocalTool base class with native=True raises (no _default_native)."""
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool

    with pytest.raises(UserError, match='native=True requires a subclass'):
        NativeOrLocalTool()


def test_native_tool_from_spec_no_args():
    """NativeTool.from_spec() with no arguments raises TypeError."""
    from pydantic_ai.capabilities.native_tool import NativeTool as NativeToolCapDirect

    with pytest.raises(TypeError, match='requires either a `tool` argument'):
        NativeToolCapDirect.from_spec()


def test_native_or_local_no_default_local():
    """NativeOrLocalTool base class _default_local() returns None."""
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool

    cap = NativeOrLocalTool(native=WebSearchTool())
    # Base class _default_local() returns None — no local fallback
    assert cap.local is None
    assert cap.get_toolset() is None


def test_native_or_local_with_explicit_native():
    """NativeOrLocalTool used directly with an explicit native and local tool."""
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool

    def my_local_tool() -> str:
        """A local fallback tool."""
        return 'local result'  # pragma: no cover

    cap = NativeOrLocalTool(native=WebSearchTool(), local=my_local_tool)
    # get_native_tools returns the explicit native tool
    assert len(cap.get_native_tools()) == 1
    assert isinstance(cap.get_native_tools()[0], WebSearchTool)
    # get_toolset wraps local with unless_native from _native_unique_id()
    toolset = cap.get_toolset()
    assert toolset is not None


def test_native_or_local_native_unique_id_non_abstract():
    """_native_unique_id() raises when native is callable (not AbstractNativeTool)."""
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool

    cap = NativeOrLocalTool.__new__(NativeOrLocalTool)
    cap.native = lambda ctx: WebSearchTool()
    cap.local = False

    with pytest.raises(UserError, match='cannot derive native unique_id'):
        cap._native_unique_id()  # pyright: ignore[reportPrivateUsage]


def test_native_or_local_base_unknown_strategy_raises():
    """`NativeOrLocalTool(local='foo')` raises a UserError from the default `_resolve_local_strategy`."""
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool

    with pytest.raises(UserError, match=r"`local='foo'` is not supported"):
        NativeOrLocalTool(native=WebSearchTool(), local='foo')


def test_native_or_local_preserves_passed_tool_instance():
    """A pre-wrapped `Tool` passed as `local` is preserved (not re-wrapped or treated as a callable)."""
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool
    from pydantic_ai.tools import Tool as ToolDirect

    def my_search(query: str) -> str:
        return f'results for {query}'  # pragma: no cover

    tool = ToolDirect(my_search)
    cap = NativeOrLocalTool(native=WebSearchTool(), local=tool)
    assert cap.local is tool


def test_native_or_local_id_kwarg_overrides_default():
    """`id=` overrides the auto-derived capability id across `NativeOrLocalTool` subclasses.

    The id is the wire-side identifier (used in `ctx.capabilities` lookup and surfaced to the model
    in the deferred-capability catalog), so users need a way to disambiguate when they instantiate
    the same capability twice in one agent.
    """
    from pydantic_ai.capabilities.native_or_local import NativeOrLocalTool
    from pydantic_ai.tools import Tool as ToolDirect

    def _nop() -> None:
        return None  # pragma: no cover

    nop = ToolDirect(_nop)

    assert NativeOrLocalTool(native=WebSearchTool(), local=nop, id='custom').id == 'custom'
    assert WebFetch(local=nop, id='custom').id == 'custom'
    assert ImageGeneration(local=False, id='custom').id == 'custom'


def test_websearch_unknown_strategy_raises():
    """WebSearch(local='not_a_real_strategy') → UserError naming the unknown strategy."""
    with pytest.raises(UserError, match='not a known strategy'):
        WebSearch(local='not_a_real_strategy')  # type: ignore[arg-type]


def test_websearch_duckduckgo_missing_install_hint(monkeypatch: pytest.MonkeyPatch):
    """`WebSearch(local='duckduckgo')` raises a UserError with install hint when the extra is missing."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.common_tools.duckduckgo':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[duckduckgo\]'):
        WebSearch(local='duckduckgo')


def test_webfetch_unknown_strategy_raises():
    """WebFetch(local='not_a_real_strategy') → UserError naming the unknown strategy."""
    with pytest.raises(UserError, match='not a known strategy'):
        WebFetch(local='not_a_real_strategy')  # type: ignore[arg-type]


def test_webfetch_local_true_install_hint(monkeypatch: pytest.MonkeyPatch):
    """`WebFetch(local=True)` raises a UserError with install hint when the `web-fetch` extra is missing."""
    import builtins

    original_import = builtins.__import__

    def mock_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == 'pydantic_ai.common_tools.web_fetch':
            raise ImportError('mocked')
        else:  # pragma: lax no cover
            return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', mock_import)
    with pytest.raises(UserError, match=r'pydantic-ai-slim\[web-fetch\]'):
        WebFetch(local=True)


def test_mcp_local_string_must_be_url_raises_user_error():
    """`MCP(url=..., local='not-a-url')` raises a `UserError` directing the user to `local=MCPToolset(...)`."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    with pytest.raises(UserError, match=r"MCP\(local='not_a_real_strategy'\) must be an `http\(s\)://` URL"):
        MCP(url='http://example.com/mcp', local='not_a_real_strategy', native=True)


def test_mcp_local_url_string_override_uses_provided_url():
    """`MCP(url=..., local='https://override...')` builds an `MCPToolset` from the override URL."""
    pytest.importorskip('mcp', reason='mcp package not installed')
    pytest.importorskip('fastmcp', reason='fastmcp package not installed')
    from pydantic_ai.mcp import MCPToolset

    cap = MCP(
        url='http://primary.example.com/mcp',
        local='https://override.example.com/mcp',
        native=True,
    )
    assert isinstance(cap.local, MCPToolset)


def test_validate_capability_not_dataclass():
    """Custom capability type without @dataclass raises ValueError."""
    from pydantic_ai.agent.spec import get_capability_registry

    class NotADataclass(AbstractCapability[Any]):
        pass

    with pytest.raises(ValueError, match='must be decorated with `@dataclass`'):
        get_capability_registry(custom_types=(NotADataclass,))


async def test_deferred_capability_without_id_set_after_construction_raises_at_run() -> None:
    """`defer_loading` flipped on after construction escapes the eager check, so the run-time guard still fires."""

    @dataclass
    class DeferredCap(AbstractCapability):
        pass

    cap = DeferredCap()
    # Not deferred at construction, so the eager check passes; the run-time check is what catches it.
    agent = Agent(TestModel(), capabilities=[cap])
    cap.defer_loading = True
    assert cap.id is None

    with pytest.raises(UserError, match='stable explicit `id` values'):
        await agent.run('hi')

    assert DeferredCap(id='stable', defer_loading=True).id == 'stable'


async def test_plain_class_capability_can_use_class_metadata() -> None:
    """A plain class subclass can declare metadata without dataclass or super calls."""

    class DeferredCap(AbstractCapability):
        id = 'plain-deferred'
        description = 'Plain class deferred capability.'
        defer_loading = True

    cap = DeferredCap()
    capability_map, available_ids = await _registered_capability_context(cap)

    assert capability_map == {'plain-deferred': cap}
    assert 'plain-deferred' not in available_ids
    assert cap.defer_loading is True
    assert cap.get_description() == 'Plain class deferred capability.'


async def test_custom_init_capability_can_initialize_metadata_without_post_init() -> None:
    """Custom capability init can initialize metadata without a base-class ritual."""

    class DeferredCap(AbstractCapability):
        def __init__(self, *, id: str | None = None, defer_loading: bool = False) -> None:
            self.id = id
            self.description = None
            self.defer_loading = defer_loading

    cap = DeferredCap(id='stable', defer_loading=True)
    capability_map, available_ids = await _registered_capability_context(cap)

    assert cap.id == 'stable'
    assert cap.defer_loading is True
    assert capability_map == {'stable': cap}
    assert 'stable' not in available_ids

    non_deferred_cap = DeferredCap()
    non_deferred_capability_map, non_deferred_available_ids = await _registered_capability_context(non_deferred_cap)
    assert non_deferred_cap.id is None
    assert non_deferred_cap.description is None
    assert non_deferred_cap.defer_loading is False
    assert list(non_deferred_capability_map.values()) == [non_deferred_cap]
    # No `id`, so the registry keys it by a run-local handle rather than a name.
    (handle,) = non_deferred_capability_map
    assert re.fullmatch(r'<deferred_cap:[0-9a-f]{6}>', handle), handle
    assert handle in non_deferred_available_ids


async def test_duplicate_explicit_capability_ids_set_after_construction_raise_at_run() -> None:
    """Ids that only collide after construction escape the eager check, so run registration still rejects them.

    Two *different* classes under one id can never be combined: no one class can say how they
    compose, so this is rejected outright rather than offered to `combine`.
    """

    @dataclass
    class FirstCap(AbstractCapability):
        pass

    @dataclass
    class SecondCap(AbstractCapability):
        pass

    first = FirstCap(id='same')
    second = SecondCap()  # no id at construction, so the eager check passes
    agent = Agent(TestModel(), capabilities=[first, second])
    second.id = 'same'  # collision introduced after construction

    with pytest.raises(UserError, match="Capability id 'same' is used by capabilities of different types"):
        await agent.run('hi')


async def test_anonymous_non_deferred_capabilities_get_run_local_ids() -> None:
    """Anonymous non-deferred capabilities are present in run context, keyed by a handle.

    Run-local is what the keys always were; they now say so. The pair used to be `plain_cap` and
    `plain_cap_2`, numbered from the order they were listed in, so which one was `plain_cap_2`
    moved when the list did.
    """

    @dataclass
    class PlainCap(AbstractCapability):
        pass

    first = PlainCap()
    second = PlainCap()
    capability_map, available_ids = await _registered_capability_context(first, second)

    handles = list(capability_map)
    assert len(handles) == 2, handles
    assert all(re.fullmatch(r'<plain_cap:[0-9a-f]{6}>', handle) for handle in handles), handles
    assert list(capability_map.values()) == [first, second]
    assert first.id is None
    assert second.id is None
    assert set(handles) <= available_ids


def _bare_local(query: str) -> str:
    """Local search fallback."""
    return 'result'  # pragma: no cover


async def test_one_off_capabilities_carry_a_stable_default_id() -> None:
    """Capabilities covering a single fixed concern name themselves, so durable execution can key on
    them without the user naming something they never constructed."""
    assert WebSearch(local=_bare_local).id == 'web_search'
    assert WebFetch(local=_bare_local).id == 'web_fetch'
    assert ImageGeneration(fallback_subagent_model='openai-responses:gpt-5.4').id == 'image_generation'
    assert XSearch(fallback_subagent_model='xai:grok-4.3').id == 'x_search'
    assert Thinking().id == 'thinking'
    assert Instrumentation().id == 'instrumentation'
    assert ReinjectSystemPrompt().id == 'reinject_system_prompt'
    assert RaiseContentFilterError().id == 'raise_content_filter_error'
    # The user's own id always wins, and `id=None` opts back into the derived, disambiguated ids.
    assert Thinking(id='mine').id == 'mine'
    assert Thinking(id=None).id is None


async def test_two_one_off_capabilities_in_one_layer_combine() -> None:
    """A fixed id means two of them are one configuration stated twice, so `combine` keeps the last."""
    capability_map, _ = await _registered_capability_context(Thinking(effort='low'), Thinking(effort='high'))
    thinking = capability_map['thinking']
    assert isinstance(thinking, Thinking)
    assert thinking.effort == 'high'


async def test_one_off_capability_with_id_none_is_still_disambiguated() -> None:
    """`id=None` is the documented escape hatch back to per-occurrence keys.

    Both survive as separate entries, which is what the escape hatch is for; neither is named.
    """
    first = Thinking(effort='low', id=None)
    second = Thinking(effort='high', id=None)
    capability_map, _ = await _registered_capability_context(first, second)

    handles = list(capability_map)
    assert len(handles) == 2, handles
    assert all(re.fullmatch(r'<thinking:[0-9a-f]{6}>', handle) for handle in handles), handles
    assert list(capability_map.values()) == [first, second]


async def test_run_level_one_off_capability_supersedes_the_agent_level_one() -> None:
    """A shared id across layers is `combine` choosing the last, not a separate override mechanism:
    the registry and the composed tree agree on a single owner."""
    offered: list[list[str]] = []

    def capture(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append(sorted(tool.name for tool in (info.function_tools or [])))
        return make_text_response('done')

    def agent_level(query: str) -> str:
        """Agent-level search."""
        return 'agent'  # pragma: no cover

    def run_level(topic: str) -> str:
        """Run-level search."""
        return 'run'  # pragma: no cover

    agent = Agent(FunctionModel(capture), capabilities=[WebSearch(native=False, local=agent_level)])
    await agent.run('hi', capabilities=[WebSearch(native=False, local=run_level)])

    assert offered == [['run_level']]


async def test_capability_reused_across_layers_keeps_one_occurrence() -> None:
    """The same instance may appear on the agent and be passed again for the run. Combining leaves
    exactly one occurrence rather than dropping every one of them."""
    shared = Thinking(effort='low')
    agent = Agent(FunctionModel(lambda _messages, _info: make_text_response('done')), capabilities=[shared])
    result = await agent.run('hi', capabilities=[shared])
    assert result.output == 'done'


async def test_distinct_ids_keep_both_one_off_capabilities() -> None:
    """Naming them apart is the documented way to run two, and `combine` is never consulted."""
    offered: list[list[str]] = []

    def capture(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append(sorted(tool.name for tool in (info.function_tools or [])))
        return make_text_response('done')

    def agent_level(query: str) -> str:
        """Agent-level search."""
        return 'agent'  # pragma: no cover

    def run_level(topic: str) -> str:
        """Run-level search."""
        return 'run'  # pragma: no cover

    agent = Agent(FunctionModel(capture), capabilities=[WebSearch(native=False, local=agent_level, id='agent')])
    await agent.run('hi', capabilities=[WebSearch(native=False, local=run_level, id='run')])

    assert offered == [['agent_level', 'run_level']]
