from __future__ import annotations as _annotations

import asyncio
import base64
import copy
import datetime
import json
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from types import MethodType
from typing import Annotated, Any, Literal, NotRequired, ParamSpec, Self, TypeVar

import pytest
from dirty_equals import IsJson, IsList

# `StatusCode` lives in `opentelemetry-api`, a core dependency, so it needs no guard.
from opentelemetry import baggage as otel_baggage, context as otel_context
from opentelemetry.baggage import set_baggage
from opentelemetry.context import Context, attach, detach
from opentelemetry.trace import Link, SpanKind, StatusCode
from opentelemetry.trace.span import TraceState
from opentelemetry.util.types import Attributes
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    TypeAdapter,
    ValidationError,
    model_serializer,
)
from typing_extensions import TypedDict

from pydantic_ai import (
    Agent,
    AgentRunResult,
    BinaryContent,
    EndStrategy,
    MessageHistoryMutatedWarning,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    _otel_messages,
    tool_manager,
)
from pydantic_ai._tool_args_trace import ToolArgsTrace
from pydantic_ai._utils import get_traceparent
from pydantic_ai._warnings import PydanticAIDeprecationWarning
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    CapabilityOrdering,
    CombinedCapability,
    HandleDeferredToolCalls,
    Hooks,
    ProcessHistory,
    RawToolArgs,
    WrapModelRequestHandler,
    WrapperCapability,
    WrapRunHandler,
    WrapToolExecuteHandler,
    WrapToolValidateHandler,
)
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.conversation import Conversation
from pydantic_ai.durable_exec import (
    JSON_CODEC,
    BaseDurabilityCapability,
    CallableOperationBackend,
    DurabilityEngineSpec,
    DurableOperationId,
    JournalOperationNamer,
    OperationConfigRole,
)
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ModelHTTPError,
    ModelRetry,
    SkipToolExecution,
    SkipToolValidation,
    ToolFailed,
    UnexpectedModelBehavior,
)
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import OutputContext, PromptedOutput, TextOutput
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import (
    DeferredToolRequests,
    DeferredToolResults,
    RunContext,
    ToolApproved,
    ToolDefinition,
    ToolDenied,
)
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai.toolsets.function import FunctionToolset
from pydantic_ai.toolsets.wrapper import WrapperToolset
from pydantic_ai.usage import RequestUsage, RunUsage
from tests.function_model_prefix import HOOK_REWRITES_REQUEST, INSTRUCTIONS_CHANGE_MID_RUN

from ._inline_snapshot import snapshot
from .conftest import IsDatetime, IsInt, IsStr, approval_decision_events, strip_logfire_metrics, try_import
from .continuation_utils import ScriptedContinuationModel, StreamSegment

with try_import():
    # `opentelemetry-sdk` arrives with the `logfire` extra, so it is not importable in the
    # `pydantic-ai-slim` / `pydantic-evals` install groups either.
    from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.sdk.trace.sampling import ALWAYS_OFF, ALWAYS_ON, Decision, Sampler, SamplingResult

try:
    import logfire
    from logfire.testing import CaptureLogfire
except ImportError:  # pragma: lax no cover
    logfire_installed = False
else:
    logfire_installed = True


class SpanSummary(TypedDict):
    id: int
    name: str
    message: str
    children: NotRequired[list[SpanSummary]]


@dataclass(init=False)
class LogfireSummary:
    traces: list[SpanSummary]
    attributes: dict[int, dict[str, Any]]

    def __init__(self, capfire: CaptureLogfire):
        spans = capfire.exporter.exported_spans_as_dict()
        spans.sort(key=lambda s: s['start_time'])
        self.traces = []
        span_lookup: dict[tuple[str, str], SpanSummary] = {}
        self.attributes = {}
        id_counter = 0
        for span in spans:
            tid = span['context']['trace_id'], span['context']['span_id']
            span_lookup[tid] = span_summary = SpanSummary(
                id=id_counter, name=span['name'], message=span['attributes']['logfire.msg']
            )
            # `logfire.metrics` is a logfire-version-dependent span decoration (added in 4.3x): newer
            # logfire attaches the aggregated `gen_ai.client.token.usage` metric to spans, older does not.
            # Strip it so these assertions hold across the supported logfire range; the token usage itself
            # is still covered by the stable `gen_ai.usage.*` attributes and `get_collected_metrics()`.
            self.attributes[id_counter] = {k: v for k, v in span['attributes'].items() if k != 'logfire.metrics'}
            id_counter += 1
            if parent := span['parent']:
                parent_span = span_lookup[(parent['trace_id'], parent['span_id'])]
                parent_span.setdefault('children', []).append(span_summary)
            else:
                self.traces.append(span_summary)


@pytest.fixture
def get_logfire_summary(capfire: CaptureLogfire) -> Callable[[], LogfireSummary]:
    def get_summary() -> LogfireSummary:
        return LogfireSummary(capfire)

    return get_summary


def deprecated_instrumentation_settings(version: Literal[2, 3, 4], **kwargs: Any) -> InstrumentationSettings:
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'Instrumentation format versions 2, 3, and 4 are deprecated',
    ):
        return InstrumentationSettings(version=version, **kwargs)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [
        True,
        False,
        deprecated_instrumentation_settings(version=2),
        deprecated_instrumentation_settings(version=3),
    ],
)
def test_logfire(
    get_logfire_summary: Callable[[], LogfireSummary],
    instrument: InstrumentationSettings | bool,
    capfire: CaptureLogfire,
) -> None:
    class InstrumentedToolset(WrapperToolset):
        async def __aenter__(self) -> Self:
            with logfire.span('toolset_enter'):  # pyright: ignore[reportPossiblyUnboundVariable]
                await super().__aenter__()
                return self

        async def __aexit__(self, *args: Any) -> bool | None:
            with logfire.span('toolset_exit'):  # pyright: ignore[reportPossiblyUnboundVariable]
                return await super().__aexit__(*args)

        async def call_tool(
            self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
        ) -> Any:
            with logfire.span('toolset_call_tool {name}', name=name):  # pyright: ignore[reportPossiblyUnboundVariable]
                return await super().call_tool(name, tool_args, ctx, tool)

    toolset = FunctionToolset()

    @toolset.tool_plain
    async def my_ret(x: int) -> str:
        return str(x + 1)

    if instrument:
        toolset = InstrumentedToolset(toolset)

    capabilities = (
        [
            Instrumentation(
                settings=instrument if isinstance(instrument, InstrumentationSettings) else InstrumentationSettings()
            )
        ]
        if instrument
        else []
    )
    my_agent = Agent(
        model=TestModel(),
        toolsets=[toolset],
        capabilities=capabilities,
        metadata={'env': 'test'},
    )

    result = my_agent.run_sync('Hello')
    assert result.output == snapshot('{"my_ret":"1"}')

    summary = get_logfire_summary()
    if instrument is False:
        assert summary.traces == []
        return

    if instrument is True or (isinstance(instrument, InstrumentationSettings) and instrument.version >= 3):
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'toolset_enter', 'message': 'toolset_enter'},
                        {'id': 2, 'name': 'chat test', 'message': 'chat test'},
                        {
                            'id': 3,
                            'name': 'execute_tool my_ret',
                            'message': 'running tool: my_ret',
                            'children': [
                                {'id': 4, 'name': 'toolset_call_tool {name}', 'message': 'toolset_call_tool my_ret'}
                            ],
                        },
                        {'id': 5, 'name': 'chat test', 'message': 'chat test'},
                        {'id': 6, 'name': 'toolset_exit', 'message': 'toolset_exit'},
                    ],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'toolset_enter', 'message': 'toolset_enter'},
                        {'id': 2, 'name': 'chat test', 'message': 'chat test'},
                        {
                            'id': 3,
                            'name': 'running tool',
                            'message': 'running tool: my_ret',
                            'children': [
                                {'id': 4, 'name': 'toolset_call_tool {name}', 'message': 'toolset_call_tool my_ret'}
                            ],
                        },
                        {'id': 5, 'name': 'chat test', 'message': 'chat test'},
                        {'id': 6, 'name': 'toolset_exit', 'message': 'toolset_exit'},
                    ],
                }
            ]
        )

    if isinstance(instrument, InstrumentationSettings) and instrument.version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'toolset_enter', 'message': 'toolset_enter'},
                        {'id': 2, 'name': 'chat test', 'message': 'chat test'},
                        {
                            'id': 3,
                            'name': 'running tool',
                            'message': 'running tool: my_ret',
                            'children': [
                                {'id': 4, 'name': 'toolset_call_tool {name}', 'message': 'toolset_call_tool my_ret'}
                            ],
                        },
                        {'id': 5, 'name': 'chat test', 'message': 'chat test'},
                        {'id': 6, 'name': 'toolset_exit', 'message': 'toolset_exit'},
                    ],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'toolset_enter', 'message': 'toolset_enter'},
                        {'id': 2, 'name': 'chat test', 'message': 'chat test'},
                        {
                            'id': 3,
                            'name': 'execute_tool my_ret',
                            'message': 'running tool: my_ret',
                            'children': [
                                {'id': 4, 'name': 'toolset_call_tool {name}', 'message': 'toolset_call_tool my_ret'}
                            ],
                        },
                        {'id': 5, 'name': 'chat test', 'message': 'chat test'},
                        {'id': 6, 'name': 'toolset_exit', 'message': 'toolset_exit'},
                    ],
                }
            ]
        )

    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': '{"my_ret":"1"}',
            'gen_ai.aggregated_usage.input_tokens': 103,
            'gen_ai.aggregated_usage.output_tokens': 12,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'my_ret',
                                    'arguments': {'x': 0},
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'my_ret',
                                    'result': '1',
                                }
                            ],
                        },
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': '{"my_ret":"1"}'}]},
                    ]
                )
            ),
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{"pydantic_ai.toolsets.FunctionToolset":[{}]}',
            'metadata': '{"env":"test"}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'metadata': {'type': 'array'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )
    chat_span_attributes = next(
        attrs for attrs in summary.attributes.values() if attrs.get('gen_ai.operation.name', None) == 'chat'
    )
    if hasattr(capfire, 'get_collected_metrics'):  # pragma: no branch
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
                                    'gen_ai.provider.name': 'test',
                                    'gen_ai.system': 'test',
                                    'gen_ai.operation.name': 'chat',
                                    'gen_ai.request.model': 'test',
                                    'gen_ai.response.model': 'test',
                                    'gen_ai.token.type': 'input',
                                },
                                'start_time_unix_nano': IsInt(),
                                'time_unix_nano': IsInt(),
                                'count': 2,
                                'sum': 103,
                                'scale': 12,
                                'zero_count': 0,
                                'positive': {
                                    'offset': 23234,
                                    'bucket_counts': IsList(length=...),
                                },
                                'negative': {'offset': 0, 'bucket_counts': [0]},
                                'flags': 0,
                                'min': 51,
                                'max': 52,
                                'exemplars': IsList(length=...),
                            },
                            {
                                'attributes': {
                                    'gen_ai.provider.name': 'test',
                                    'gen_ai.system': 'test',
                                    'gen_ai.operation.name': 'chat',
                                    'gen_ai.request.model': 'test',
                                    'gen_ai.response.model': 'test',
                                    'gen_ai.token.type': 'output',
                                },
                                'start_time_unix_nano': IsInt(),
                                'time_unix_nano': IsInt(),
                                'count': 2,
                                'sum': 12,
                                'scale': 7,
                                'zero_count': 0,
                                'positive': {
                                    'offset': 255,
                                    'bucket_counts': IsList(length=...),
                                },
                                'negative': {'offset': 0, 'bucket_counts': [0]},
                                'flags': 0,
                                'min': 4,
                                'max': 8,
                                'exemplars': IsList(length=...),
                            },
                        ],
                        'aggregation_temporality': 1,
                    },
                }
            ]
        )

    messages_attributes = {
        k: chat_span_attributes.pop(k)
        for k in ['events', 'gen_ai.input.messages', 'gen_ai.output.messages']
        if k in chat_span_attributes
    }
    assert messages_attributes == snapshot(
        {
            'gen_ai.input.messages': IsJson(
                snapshot([{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}])
            ),
            'gen_ai.output.messages': IsJson(
                snapshot(
                    [
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'my_ret',
                                    'arguments': {'x': 0},
                                }
                            ],
                        }
                    ]
                )
            ),
        }
    )

    assert chat_span_attributes == snapshot(
        {
            'gen_ai.operation.name': 'chat',
            'gen_ai.provider.name': 'test',
            'gen_ai.system': 'test',
            'gen_ai.request.model': 'test',
            'model_request_parameters': IsJson(
                snapshot(
                    {
                        'function_tools': [
                            {
                                'name': 'my_ret',
                                'description': None,
                                'parameters_json_schema': {
                                    'additionalProperties': False,
                                    'properties': {'x': {'type': 'integer'}},
                                    'required': ['x'],
                                    'type': 'object',
                                },
                                'outer_typed_dict_key': None,
                                'strict': None,
                                'sequential': False,
                                'kind': 'function',
                                'metadata': None,
                                'annotations': None,
                                'timeout': None,
                                'durable': None,
                                'ui_visibility': None,
                                'defer_loading': False,
                                'toolset_id': None,
                                'unless_native': None,
                                'with_native': None,
                                'unless_tool_kind': None,
                                'tool_kind': None,
                                'return_schema': None,
                                'include_return_schema': None,
                                'capability_id': None,
                            }
                        ],
                        'native_tools': [],
                        'tool_visibility': {'my_ret': 'visible'},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'text',
                        'output_tools': [],
                        'output_object': None,
                        'prompted_output_template': None,
                        'allow_text_output': True,
                        'allow_image_output': False,
                        'instruction_parts': None,
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    }
                )
            ),
            'gen_ai.tool.definitions': '[{"type":"function","name":"my_ret","parameters":{"additionalProperties":false,"properties":{"x":{"type":"integer"}},"required":["x"],"type":"object"}}]',
            'logfire.json_schema': IsJson(),
            'gen_ai.conversation.id': IsStr(),
            'logfire.span_type': 'span',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'pydantic_ai.active_capabilities': ('instrumentation', 'tool_search'),
            'logfire.msg': 'chat test',
            'gen_ai.response.model': 'test',
            'gen_ai.usage.input_tokens': 51,
            'gen_ai.usage.output_tokens': 4,
        }
    )


def _test_logfire_metadata_values_callable_dict(ctx: RunContext[Any]) -> dict[str, str]:
    return {'model_name': ctx.model.model_name}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_logfire_explicit_run_id(get_logfire_summary: Callable[[], LogfireSummary]) -> None:
    """An explicit `run_id=` is emitted as `gen_ai.agent.call.id` on the agent run span."""
    agent = Agent(
        model=TestModel(custom_output_text='ok'),
        name='run_id_agent',
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    result = agent.run_sync('Hello', run_id='run-from-api-42')
    assert result.run_id == 'run-from-api-42'

    summary = get_logfire_summary()
    agent_run_attrs = next(
        attrs for attrs in summary.attributes.values() if attrs.get('gen_ai.operation.name') == 'invoke_agent'
    )
    assert agent_run_attrs['gen_ai.agent.call.id'] == 'run-from-api-42'


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    ('metadata', 'expected'),
    [
        pytest.param({'env': 'test'}, '{"env":"test"}', id='dict'),
        pytest.param(_test_logfire_metadata_values_callable_dict, '{"model_name":"test"}', id='callable-dict'),
    ],
)
def test_logfire_metadata_values(
    get_logfire_summary: Callable[[], LogfireSummary],
    metadata: dict[str, Any] | Callable[[RunContext[Any]], dict[str, Any]],
    expected: dict[str, Any],
) -> None:
    agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=deprecated_instrumentation_settings(version=2))],
        metadata=metadata,
    )
    agent.run_sync('Hello')

    summary = get_logfire_summary()
    assert summary.attributes[0]['metadata'] == expected


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_logfire_metadata_override(get_logfire_summary: Callable[[], LogfireSummary]) -> None:
    agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=deprecated_instrumentation_settings(version=2))],
        metadata={'env': 'base'},
    )
    with agent.override(metadata={'env': 'override'}):
        agent.run_sync('Hello')

    summary = get_logfire_summary()
    assert summary.attributes[0]['metadata'] == '{"env":"override"}'


def _run_with_span_metadata_keys(
    capfire: CaptureLogfire, settings: InstrumentationSettings, metadata: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    def final_output(x: int) -> int:
        return x

    agent = Agent(
        model=TestModel(),
        output_type=final_output,
        capabilities=[Instrumentation(settings=settings)],
        metadata=metadata,
    )

    @agent.tool_plain
    def get_number() -> int:
        return 1

    agent.run_sync('Hello')

    by_operation: dict[str, list[dict[str, Any]]] = {}
    for span in capfire.exporter.exported_spans_as_dict():
        by_operation.setdefault(span['attributes']['gen_ai.operation.name'], []).append(span['attributes'])
    return by_operation


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_span_metadata_keys(capfire: CaptureLogfire, include_content: bool) -> None:
    """Named run metadata keys are recorded on the run, model request and tool spans, with or without content.

    This is not a VCR test: it checks which attributes the run's spans carry, which no provider response changes.
    """
    settings = InstrumentationSettings(
        include_content=include_content, span_metadata_keys=['tenant', 'attempts', 'tags', 'missing', 'unset']
    )
    by_operation = _run_with_span_metadata_keys(
        capfire, settings, {'tenant': 'acme', 'attempts': 3, 'tags': ['a', 'b'], 'unset': None, 'unlisted': 'x'}
    )

    # `invoke_agent`, `chat`, `execute_tool` for the plain tool and for the output tool
    assert {op: len(spans) for op, spans in by_operation.items()} == {'invoke_agent': 1, 'chat': 2, 'execute_tool': 2}
    for spans in by_operation.values():
        for attrs in spans:
            assert attrs['pydantic_ai.run.metadata.tenant'] == 'acme'
            assert attrs['pydantic_ai.run.metadata.attempts'] == 3
            assert attrs['pydantic_ai.run.metadata.tags'] == '["a","b"]'
            assert 'pydantic_ai.run.metadata.missing' not in attrs
            assert 'pydantic_ai.run.metadata.unset' not in attrs
            assert 'pydantic_ai.run.metadata.unlisted' not in attrs


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_binary_content', [True, False])
def test_span_metadata_keys_honor_include_binary_content(capfire: CaptureLogfire, include_binary_content: bool) -> None:
    """A metadata value holding binary content follows `include_binary_content`.

    This is not a VCR test: it checks which attributes the run's spans carry, which no provider response changes.
    """
    settings = InstrumentationSettings(include_binary_content=include_binary_content, span_metadata_keys=['files'])
    image = BinaryContent(data=b'secret-bytes', media_type='image/png')
    by_operation = _run_with_span_metadata_keys(capfire, settings, {'files': [image]})

    encoded = base64.b64encode(b'secret-bytes').decode()
    for spans in by_operation.values():
        for attrs in spans:
            value = attrs['pydantic_ai.run.metadata.files']
            assert 'image/png' in value
            assert (encoded in value) is include_binary_content


def test_span_metadata_keys_rejects_a_single_string() -> None:
    """A string is a sequence of characters, so it would silently record nothing: it raises instead.

    This is not a VCR test: it checks the settings' constructor, which makes no request.
    """
    with pytest.raises(TypeError, match=r"not a single string: use `\('tenant',\)`"):
        InstrumentationSettings(span_metadata_keys='tenant')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_span_metadata_keys_default_records_nothing(capfire: CaptureLogfire) -> None:
    """Without `span_metadata_keys`, no span records run metadata attributes.

    This is not a VCR test: it checks which attributes the run's spans carry, which no provider response changes.
    """
    by_operation = _run_with_span_metadata_keys(capfire, InstrumentationSettings(), {'tenant': 'acme'})

    assert {op: len(spans) for op, spans in by_operation.items()} == {'invoke_agent': 1, 'chat': 2, 'execute_tool': 2}
    for spans in by_operation.values():
        for attrs in spans:
            assert not any(key.startswith('pydantic_ai.run.metadata.') for key in attrs)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_span_metadata_keys_tool_validation_error_span(capfire: CaptureLogfire) -> None:
    """A tool call that fails validation still records the named keys on its span.

    This is not a VCR test: it checks which attributes the run's spans carry, which no provider response changes.
    """
    agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings(span_metadata_keys=['tenant']))],
        metadata={'tenant': 'acme'},
    )

    @agent.tool_plain
    def get_number(x: int) -> int:
        return x  # pragma: no cover

    def call_with_bad_args(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('get_number', {'x': 'not-an-int'})])
        return ModelResponse(parts=[TextPart('done')])

    with agent.override(model=FunctionModel(call_with_bad_args)):
        agent.run_sync('Hello')

    tool_spans = [
        span['attributes']
        for span in capfire.exporter.exported_spans_as_dict()
        if span['attributes'].get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert tool_spans
    assert all(attrs['pydantic_ai.run.metadata.tenant'] == 'acme' for attrs in tool_spans)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_logfire_streaming_records_time_to_first_chunk(capfire: CaptureLogfire) -> None:
    """A streaming agent run records `gen_ai.response.time_to_first_chunk` (and the deprecated
    `gen_ai.client.operation.time_to_first_chunk`) on the model-request span, and
    `gen_ai.client.operation.time_to_first_chunk` as a histogram metric (value is non-deterministic, so assert shape)."""
    agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    async with agent.run_stream('Hello') as result:
        async for _ in result.stream_text(delta=True):
            pass

    chat_spans = [
        s for s in capfire.exporter.exported_spans_as_dict() if s['attributes'].get('gen_ai.operation.name') == 'chat'
    ]
    assert chat_spans
    for span in chat_spans:
        ttft = span['attributes'].get('gen_ai.response.time_to_first_chunk')
        assert isinstance(ttft, float)
        assert span['attributes'].get('gen_ai.client.operation.time_to_first_chunk') == ttft

    # Pin the histogram emission through the agent-flow path (capability handler -> req_ctx ->
    # finish), not just the metric name, so a regression that drops the value between the handler
    # and `finish` can't slip through.
    ttft_metrics = [
        m for m in capfire.get_collected_metrics() if m['name'] == 'gen_ai.client.operation.time_to_first_chunk'
    ]
    assert len(ttft_metrics) == 1
    assert ttft_metrics[0]['unit'] == 's'
    assert len(ttft_metrics[0]['data']['data_points']) == 1


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
def test_instructions_with_structured_output(
    get_logfire_summary: Callable[[], LogfireSummary], instrument: InstrumentationSettings
) -> None:
    @dataclass
    class MyOutput:
        content: str

    my_agent = Agent(
        model=TestModel(),
        instructions='Here are some instructions',
        capabilities=[Instrumentation(settings=instrument)],
    )

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == MyOutput(content='a')

    summary = get_logfire_summary()
    chat_span_attributes = summary.attributes[1]
    if instrument.version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )

    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': '{"content":"a"}',
            'gen_ai.aggregated_usage.input_tokens': 51,
            'gen_ai.aggregated_usage.output_tokens': 5,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'arguments': {'content': 'a'},
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'result': 'Final result processed.',
                                }
                            ],
                        },
                    ]
                )
            ),
            'gen_ai.system_instructions': '[{"type":"text","content":"Here are some instructions"}]',
            'pydantic_ai.instructions': '[{"source":{"kind":"agent"},"name":null,"dynamic":false}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )

    assert chat_span_attributes['gen_ai.input.messages'] == IsJson(
        snapshot([{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}])
    )
    assert chat_span_attributes['gen_ai.output.messages'] == IsJson(
        snapshot(
            [
                {
                    'role': 'assistant',
                    'parts': [
                        {
                            'type': 'tool_call',
                            'id': IsStr(),
                            'name': 'final_result',
                            'arguments': {'content': 'a'},
                        }
                    ],
                }
            ]
        )
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_instructions_with_structured_output_exclude_content(get_logfire_summary: Callable[[], LogfireSummary]) -> None:
    @dataclass
    class MyOutput:
        content: str

    settings: InstrumentationSettings = InstrumentationSettings(include_content=False)

    my_agent = Agent(
        model=TestModel(), instructions='Here are some instructions', capabilities=[Instrumentation(settings=settings)]
    )

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == snapshot(MyOutput(content='a'))

    summary = get_logfire_summary()
    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'gen_ai.aggregated_usage.input_tokens': 51,
            'gen_ai.aggregated_usage.output_tokens': 5,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                }
                            ],
                        },
                    ]
                )
            ),
            'pydantic_ai.instructions': '[{"source":{"kind":"agent"},"name":null,"dynamic":false}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )
    chat_span_attributes = summary.attributes[1]
    assert chat_span_attributes['gen_ai.input.messages'] == IsJson(
        snapshot(
            [
                {'role': 'user', 'parts': [{'type': 'text'}]},
            ]
        )
    )
    assert chat_span_attributes['gen_ai.output.messages'] == IsJson(
        snapshot(
            [
                {
                    'role': 'assistant',
                    'parts': [
                        {
                            'type': 'tool_call',
                            'id': IsStr(),
                            'name': 'final_result',
                        }
                    ],
                }
            ]
        )
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'settings',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
def test_prompted_output_schema_instructions_do_not_set_variable_instructions(
    get_logfire_summary: Callable[[], LogfireSummary],
    settings: InstrumentationSettings,
) -> None:
    class City(BaseModel):
        name: str
        population: int

    my_agent = Agent(
        model=TestModel(custom_output_text='{"name":"Paris","population":2148000}'),
        instructions='Be helpful',
        capabilities=[Instrumentation(settings=settings)],
        output_type=PromptedOutput(City, template='Return JSON matching this schema:\n{schema}'),
    )

    result = my_agent.run_sync('Tell me about Paris')
    assert result.output == City(name='Paris', population=2148000)

    summary = get_logfire_summary()
    agent_run_attrs = summary.attributes[0]
    assert 'Be helpful' in agent_run_attrs['gen_ai.system_instructions']
    assert 'pydantic_ai.variable_instructions' not in agent_run_attrs


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.anyio
@pytest.mark.parametrize('streaming', [False, True])
async def test_chat_span_captures_request_before_wrapper_restores_it(capfire: CaptureLogfire, streaming: bool) -> None:
    sent_messages: list[ModelMessage] = []

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent_messages.extend(messages)
        return ModelResponse(parts=[TextPart('done')])

    async def stream_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        sent_messages.extend(messages)
        yield 'done'

    class EphemeralRequestContext(AbstractCapability[Any]):
        async def wrap_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            handler: WrapModelRequestHandler,
        ) -> ModelResponse:
            original_messages = request_context.messages
            request_context.messages = [
                *original_messages,
                ModelRequest(parts=[UserPromptPart('temporary reminder')]),
            ]
            try:
                return await handler(request_context)
            finally:
                request_context.messages = original_messages

    agent = Agent(
        FunctionModel(model_fn, stream_function=stream_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), EphemeralRequestContext()],
    )

    if streaming:
        async with agent.run_stream('hello') as stream:
            assert await stream.get_output() == 'done'
    else:
        assert (await agent.run('hello')).output == 'done'
    assert any(
        isinstance(part, UserPromptPart) and part.content == 'temporary reminder'
        for message in sent_messages
        for part in message.parts
    )
    chat_span = next(span for span in _get_spans(capfire) if span['name'].startswith('chat '))
    assert chat_span['attributes']['gen_ai.input.messages'] == snapshot(
        [
            {
                'role': 'user',
                'parts': [
                    {'type': 'text', 'content': 'hello'},
                    {'type': 'text', 'content': 'temporary reminder'},
                ],
            }
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.anyio
async def test_chat_span_records_response_rejected_by_after_hook(capfire: CaptureLogfire) -> None:
    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(
            parts=[TextPart(f'response {call_count}')],
            usage=RequestUsage(input_tokens=call_count * 10, output_tokens=call_count),
        )

    @dataclass
    class RetryFirstResponse(AbstractCapability[Any]):
        retried: bool = False

        async def after_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            if not self.retried:
                self.retried = True
                raise ModelRetry('try again')
            return response

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RetryFirstResponse()],
    )

    assert (await agent.run('hello')).output == 'response 2'
    chat_spans = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert len(chat_spans) == 2
    rejected_span = chat_spans[0]
    _assert_span_recorded_exception(rejected_span, 'pydantic_ai.exceptions.ModelRetry', 'try again', escaped=False)
    assert rejected_span['attributes']['gen_ai.output.messages'] == snapshot(
        [{'role': 'assistant', 'parts': [{'type': 'text', 'content': 'response 1'}]}]
    )
    assert rejected_span['attributes']['gen_ai.usage.input_tokens'] == 10
    assert rejected_span['attributes']['gen_ai.usage.output_tokens'] == 1


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_chat_span_records_a_stream_the_consumer_stopped(capfire: CaptureLogfire) -> None:
    model = ScriptedContinuationModel(
        segments=[
            StreamSegment(texts=['A', 'B'], state='complete', provider_response_id='a', input_tokens=7, output_tokens=3)
        ]
    )
    agent = Agent(model, capabilities=[Instrumentation(settings=InstrumentationSettings())])

    async with agent.iter('hello') as run:
        with pytest.raises(RuntimeError, match='stop'):
            async for node in run:  # pragma: no branch
                if Agent.is_model_request_node(node):
                    async with node.stream(run.ctx) as stream:
                        async for text in stream.stream_text(debounce_by=None):  # pragma: no branch
                            if 'A' in text:
                                raise RuntimeError('stop')

    [chat_span] = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert chat_span['attributes']['gen_ai.output.messages'] == snapshot(
        [{'role': 'assistant', 'parts': [{'type': 'text', 'content': 'A'}]}]
    )
    assert chat_span['attributes']['gen_ai.usage.input_tokens'] == 7
    assert chat_span['attributes']['gen_ai.usage.output_tokens'] == 3


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.anyio
async def test_nested_instrumentation_capabilities_capture_request_and_response(capfire: CaptureLogfire) -> None:
    settings = InstrumentationSettings()
    agent = Agent(
        TestModel(),
        capabilities=[Instrumentation(id='outer', settings=settings), Instrumentation(id='inner', settings=settings)],
    )

    await agent.run('hello')

    chat_spans = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert len(chat_spans) == 2
    for span in chat_spans:
        assert 'gen_ai.input.messages' in span['attributes']
        assert 'gen_ai.output.messages' in span['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.anyio
async def test_nested_uninstrumented_agent_does_not_fill_outer_failed_chat_span(capfire: CaptureLogfire) -> None:
    inner = Agent(TestModel())

    class RunNestedThenFail(AbstractCapability[Any]):
        async def before_model_request(
            self, ctx: RunContext[Any], request_context: ModelRequestContext
        ) -> ModelRequestContext:
            await inner.run('inner secret')
            raise RuntimeError('outer request never reached its model')

    outer = Agent(
        TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RunNestedThenFail()],
    )

    with pytest.raises(RuntimeError, match='outer request never reached'):
        await outer.run('outer secret')

    chat_spans = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert len(chat_spans) == 1
    assert 'gen_ai.input.messages' not in chat_spans[0]['attributes']
    assert 'gen_ai.output.messages' not in chat_spans[0]['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.anyio
async def test_streaming_ttft_does_not_leak_to_nested_non_streaming_request(capfire: CaptureLogfire) -> None:
    inner = Agent(TestModel(), capabilities=[Instrumentation(settings=InstrumentationSettings())])

    class RunNestedAfterStream(AbstractCapability[Any]):
        async def wrap_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            handler: WrapModelRequestHandler,
        ) -> ModelResponse:
            response = await handler(request_context)
            await inner.run('inner')
            return response

    outer = Agent(
        TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RunNestedAfterStream()],
    )
    async with outer.run_stream('outer') as stream:
        await stream.get_output()

    chat_spans = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert len(chat_spans) == 2
    ttfts = [span['attributes'].get('gen_ai.response.time_to_first_chunk') for span in chat_spans]
    assert sum(isinstance(value, float) for value in ttfts) == 1


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.anyio
@pytest.mark.parametrize('streaming', [False, True])
async def test_instrumented_model_request_short_circuit_has_no_model_attributes(
    capfire: CaptureLogfire, streaming: bool
) -> None:
    class ShortCircuit(AbstractCapability[Any]):
        async def wrap_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            handler: WrapModelRequestHandler,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart('cached')])

    agent = Agent(
        TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), ShortCircuit()],
    )

    if streaming:
        async with agent.run_stream('hello') as stream:
            assert await stream.get_output() == 'cached'
    else:
        assert (await agent.run('hello')).output == 'cached'

    chat_span = next(span for span in _get_spans(capfire) if span['name'].startswith('chat '))
    assert 'gen_ai.input.messages' not in chat_span['attributes']
    assert 'gen_ai.output.messages' not in chat_span['attributes']
    assert 'gen_ai.usage.input_tokens' not in chat_span['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'settings',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
def test_stable_instructions_across_tool_calls_do_not_set_variable_instructions(
    get_logfire_summary: Callable[[], LogfireSummary],
    settings: InstrumentationSettings,
) -> None:
    @dataclass
    class MyOutput:
        content: str

    my_agent = Agent(
        model=TestModel(),
        instructions='Be helpful',
        capabilities=[Instrumentation(settings=settings)],
    )
    instruction_calls = 0

    @my_agent.tool_plain
    def my_tool() -> str:
        nonlocal instruction_calls
        instruction_calls += 1
        return 'tool result'

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == MyOutput(content='a')
    # Ensure multi-step execution occurred so instructions were compared across requests
    assert instruction_calls >= 1

    summary = get_logfire_summary()
    assert 'pydantic_ai.variable_instructions' not in summary.attributes[0]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'settings',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
def test_dynamic_instructions_toggling_from_none_sets_variable_instructions(
    get_logfire_summary: Callable[[], LogfireSummary],
    settings: InstrumentationSettings,
) -> None:
    @dataclass
    class MyOutput:
        content: str

    my_agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=settings)],
    )
    instruction_calls = 0

    @my_agent.instructions
    def instructions(_: RunContext[object]) -> str | None:
        nonlocal instruction_calls
        instruction_calls += 1
        if instruction_calls == 1:
            return None
        return 'This is a later step'

    @my_agent.tool_plain
    def my_tool() -> str:
        return 'This is a tool call'

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == MyOutput(content='a')
    # Ensure multi-step execution occurred so instructions actually toggled
    assert instruction_calls >= 2

    summary = get_logfire_summary()
    assert summary.attributes[0]['pydantic_ai.variable_instructions'] is True


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('version', [2, 3])
def test_instructions_with_structured_output_exclude_content_v2_v3(
    get_logfire_summary: Callable[[], LogfireSummary],
    version: Literal[2, 3],
) -> None:
    @dataclass
    class MyOutput:
        content: str

    settings: InstrumentationSettings = deprecated_instrumentation_settings(include_content=False, version=version)

    my_agent = Agent(
        model=TestModel(), instructions='Here are some instructions', capabilities=[Instrumentation(settings=settings)]
    )

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == MyOutput(content='a')

    summary = get_logfire_summary()

    if version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )

    # Version 2 and 3 have identical snapshots for this test case
    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'gen_ai.aggregated_usage.input_tokens': 51,
            'gen_ai.aggregated_usage.output_tokens': 5,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                }
                            ],
                        },
                    ]
                )
            ),
            'pydantic_ai.instructions': '[{"source":{"kind":"agent"},"name":null,"dynamic":false}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )
    chat_span_attributes = summary.attributes[1]
    assert chat_span_attributes == snapshot(
        {
            'gen_ai.operation.name': 'chat',
            'gen_ai.provider.name': 'test',
            'gen_ai.system': 'test',
            'gen_ai.request.model': 'test',
            'model_request_parameters': IsJson(
                snapshot(
                    {
                        'function_tools': [],
                        'native_tools': [],
                        'tool_visibility': {},
                        'revealed_tool_names': [],
                        'introduced_tool_names': [],
                        'deferred_capability_ids': [],
                        'deferred_capabilities': [],
                        'output_mode': 'tool',
                        'output_object': None,
                        'output_tools': [
                            {
                                'name': 'final_result',
                                'parameters_json_schema': {
                                    'properties': {'content': {'type': 'string'}},
                                    'required': ['content'],
                                    'title': 'MyOutput',
                                    'type': 'object',
                                },
                                'description': 'The final response which ends this conversation',
                                'outer_typed_dict_key': None,
                                'strict': None,
                                'sequential': False,
                                'kind': 'output',
                                'metadata': None,
                                'annotations': None,
                                'timeout': None,
                                'durable': None,
                                'ui_visibility': None,
                                'defer_loading': False,
                                'toolset_id': '<output>',
                                'unless_native': None,
                                'with_native': None,
                                'unless_tool_kind': None,
                                'tool_kind': None,
                                'return_schema': None,
                                'include_return_schema': None,
                                'capability_id': None,
                            }
                        ],
                        'prompted_output_template': None,
                        'allow_text_output': False,
                        'allow_image_output': False,
                        'instruction_parts': [
                            {
                                'dynamic': False,
                                'on_change': 'rewrite',
                                'name': None,
                                'id': 'agent',
                                'part_kind': 'instruction',
                            }
                        ],
                        'instruction_visibility': None,
                        'thinking': None,
                        'cache': None,
                    }
                )
            ),
            'gen_ai.tool.definitions': '[{"type":"function","name":"final_result","description":"The final response which ends this conversation","parameters":{"properties":{"content":{"type":"string"}},"required":["content"],"title":"MyOutput","type":"object"}}]',
            'logfire.span_type': 'span',
            'gen_ai.conversation.id': IsStr(),
            'logfire.msg': 'chat test',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'pydantic_ai.active_capabilities': ('instrumentation', 'tool_search'),
            'gen_ai.input.messages': IsJson(snapshot([{'role': 'user', 'parts': [{'type': 'text'}]}])),
            'pydantic_ai.instructions': '[{"source":{"kind":"agent"},"name":null,"dynamic":false}]',
            'gen_ai.output.messages': IsJson(
                snapshot(
                    [
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                }
                            ],
                        }
                    ]
                )
            ),
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'gen_ai.input.messages': {'type': 'array'},
                            'gen_ai.output.messages': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'model_request_parameters': {'type': 'object'},
                        },
                    }
                )
            ),
            'gen_ai.usage.input_tokens': 51,
            'gen_ai.usage.output_tokens': 5,
            'gen_ai.response.model': 'test',
        }
    )


def test_instrument_all():
    agent = Agent()

    def resolve():
        return agent._resolve_instrumentation_settings()  # type: ignore[reportPrivateUsage]

    Agent.instrument_all(False)
    assert resolve() is None

    Agent.instrument_all()
    settings = resolve()
    assert settings is not None
    assert settings.version == InstrumentationSettings().version

    options = InstrumentationSettings(version=5)
    Agent.instrument_all(options)
    assert resolve() is options

    Agent.instrument_all(False)
    assert resolve() is None


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_aggregated_usage_attribute_names_default(capfire: CaptureLogfire) -> None:
    """Agent run spans use aggregated usage attribute names by default."""

    def model_function(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
        # Return a response with usage that includes extra details (cache tokens)
        # to test that all gen_ai.usage.* attributes are translated
        return ModelResponse(
            parts=[TextPart('Hello!')],
            usage=RequestUsage(input_tokens=10, output_tokens=5, cache_read_tokens=2),
        )

    settings = InstrumentationSettings()
    agent = Agent(model=FunctionModel(model_function), capabilities=[Instrumentation(settings=settings)])

    await agent.run('Hello')

    spans = strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True))

    # Verify that agent run span uses aggregated_usage attribute names
    agent_run_span = next(s for s in spans if s['name'] == 'invoke_agent agent')
    assert agent_run_span['attributes'] == snapshot(
        {
            'model_name': 'function:model_function:',
            'agent_name': 'agent',
            'gen_ai.agent.name': 'agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'agent run',
            'logfire.span_type': 'span',
            'final_result': 'Hello!',
            'gen_ai.aggregated_usage.input_tokens': 10,
            'gen_ai.aggregated_usage.output_tokens': 5,
            'gen_ai.aggregated_usage.cache_read.input_tokens': 2,
            'gen_ai.aggregated_usage.details.cache_read_tokens': 2,
            'pydantic_ai.all_messages': [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Hello!'}]},
            ],
            'pydantic_ai.capabilities': {
                'pydantic_ai.capabilities.Instrumentation': [
                    {'id': 'instrumentation', 'defer_loading': False, 'active': True}
                ],
                'pydantic_ai.capabilities.ToolSearch': [{'id': 'tool_search', 'defer_loading': False, 'active': True}],
            },
            'pydantic_ai.toolsets': {},
            'logfire.json_schema': {
                'type': 'object',
                'properties': {
                    'pydantic_ai.all_messages': {'type': 'array'},
                    'pydantic_ai.capabilities': {'type': 'object'},
                    'pydantic_ai.toolsets': {'type': 'object'},
                    'final_result': {'type': 'object'},
                },
            },
        }
    )

    # Verify that model/chat span still uses standard attribute names
    chat_span = next(s for s in spans if 'chat' in s['name'])
    assert chat_span['attributes']['gen_ai.usage.input_tokens'] == 10
    assert chat_span['attributes']['gen_ai.usage.output_tokens'] == 5


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_aggregated_usage_attribute_names_can_be_disabled(capfire: CaptureLogfire) -> None:
    def model_function(messages: list[ModelRequest | ModelResponse], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('Hello!')], usage=RequestUsage(input_tokens=10, output_tokens=5))

    settings = InstrumentationSettings(use_aggregated_usage_attribute_names=False)
    agent = Agent(model=FunctionModel(model_function), capabilities=[Instrumentation(settings=settings)])

    await agent.run('Hello')

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    agent_run_span = next(s for s in spans if s['name'] == 'invoke_agent agent')
    assert agent_run_span['attributes']['gen_ai.usage.input_tokens'] == 10
    assert agent_run_span['attributes']['gen_ai.usage.output_tokens'] == 5
    assert 'gen_ai.aggregated_usage.input_tokens' not in agent_run_span['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_in_place_history_mutation_warns_and_leaves_stale_request_spans(capfire: CaptureLogfire) -> None:
    """Mutating a message already in the history in place mid-run is unsupported.

    The per-run fragment cache serves the pre-mutation bytes, so the second request span records the
    original prompt even though the mutated one was sent to the model, while the run-level
    `pydantic_ai.all_messages` (always serialized fresh) reflects the mutation — and the run warns at
    its end. This pins the documented caveat: if the cache ever becomes mutation-proof, update the
    message-history docs along with these snapshots.
    """

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('corrupt_history', {}, tool_call_id='call_1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        model=FunctionModel(model_function), capabilities=[Instrumentation(settings=InstrumentationSettings())]
    )

    @agent.tool
    async def corrupt_history(ctx: RunContext) -> str:
        first_part = ctx.messages[0].parts[0]
        assert isinstance(first_part, UserPromptPart)
        first_part.content = 'mutated prompt'
        return 'ok'

    with pytest.warns(MessageHistoryMutatedWarning, match='In-place mutation of messages'):
        result = await agent.run('original prompt')
    assert result.output == 'done'

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    chat_inputs = [s['attributes']['gen_ai.input.messages'] for s in spans if s['name'].startswith('chat ')]
    assert chat_inputs == snapshot(
        [
            [{'role': 'user', 'parts': [{'type': 'text', 'content': 'original prompt'}]}],
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'original prompt'}]},
                {
                    'role': 'assistant',
                    'parts': [{'type': 'tool_call', 'id': 'call_1', 'name': 'corrupt_history', 'arguments': {}}],
                },
                {
                    'role': 'user',
                    'parts': [
                        {'type': 'tool_call_response', 'id': 'call_1', 'name': 'corrupt_history', 'result': 'ok'}
                    ],
                },
            ],
        ]
    )
    agent_run_span = next(s for s in spans if s['name'] == 'invoke_agent agent')
    assert agent_run_span['attributes']['pydantic_ai.all_messages'] == snapshot(
        [
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'mutated prompt'}]},
            {
                'role': 'assistant',
                'parts': [{'type': 'tool_call', 'id': 'call_1', 'name': 'corrupt_history', 'arguments': {}}],
            },
            {
                'role': 'user',
                'parts': [{'type': 'tool_call_response', 'id': 'call_1', 'name': 'corrupt_history', 'result': 'ok'}],
            },
            {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'done'}]},
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_history_mutation_in_errored_run_does_not_displace_the_run_error(capfire: CaptureLogfire) -> None:
    """A run that errors after an in-place history mutation surfaces the run's own exception.

    The run-end staleness check is skipped on the error path: this suite configures warnings as
    errors, so a `MessageHistoryMutatedWarning` raised in the run's `finally` would otherwise
    displace the propagating exception.
    """

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('corrupt_history', {}, tool_call_id='call_1')])
        raise RuntimeError('model failure')

    agent = Agent(
        model=FunctionModel(model_function), capabilities=[Instrumentation(settings=InstrumentationSettings())]
    )

    @agent.tool
    async def corrupt_history(ctx: RunContext) -> str:
        first_part = ctx.messages[0].parts[0]
        assert isinstance(first_part, UserPromptPart)
        first_part.content = 'mutated prompt'
        return 'ok'

    with pytest.raises(RuntimeError, match='model failure'):
        await agent.run('original prompt')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_feedback(capfire: CaptureLogfire) -> None:
    from logfire.experimental.annotations import record_feedback

    my_agent = Agent(model=TestModel(), capabilities=[Instrumentation(settings=InstrumentationSettings())])

    async with my_agent.iter('Hello') as agent_run:
        async for _ in agent_run:
            pass
        result = agent_run.result
        assert result
        traceparent = get_traceparent(result)
        assert traceparent == get_traceparent(agent_run)
    assert traceparent == snapshot('00-00000000000000000000000000000001-0000000000000001-01')
    record_feedback(traceparent, 'factuality', 0.1, comment='the agent lied', extra={'foo': 'bar'})

    assert strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)) == snapshot(
        [
            {
                'name': 'chat test',
                'context': {'trace_id': 1, 'span_id': 3, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'start_time': 2000000000,
                'end_time': 3000000000,
                'attributes': {
                    'gen_ai.operation.name': 'chat',
                    'gen_ai.provider.name': 'test',
                    'gen_ai.system': 'test',
                    'gen_ai.request.model': 'test',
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
                    'logfire.msg': 'chat test',
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'pydantic_ai.active_capabilities': ('instrumentation', 'tool_search'),
                    'gen_ai.usage.input_tokens': 51,
                    'gen_ai.usage.output_tokens': 4,
                    'gen_ai.response.model': 'test',
                    'gen_ai.input.messages': [
                        {
                            'parts': [
                                {
                                    'type': 'text',
                                    'content': 'Hello',
                                },
                            ],
                            'role': 'user',
                        },
                    ],
                    'gen_ai.output.messages': [
                        {
                            'role': 'assistant',
                            'parts': [{'type': 'text', 'content': 'success (no tool calls)'}],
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
                },
            },
            {
                'name': 'invoke_agent my_agent',
                'context': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
                'parent': None,
                'start_time': 1000000000,
                'end_time': 4000000000,
                'attributes': {
                    'model_name': 'test',
                    'agent_name': 'my_agent',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'gen_ai.operation.name': 'invoke_agent',
                    'logfire.msg': 'my_agent run',
                    'logfire.span_type': 'span',
                    'final_result': 'success (no tool calls)',
                    'gen_ai.aggregated_usage.input_tokens': 51,
                    'gen_ai.aggregated_usage.output_tokens': 4,
                    'pydantic_ai.all_messages': [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'success (no tool calls)'}]},
                    ],
                    'pydantic_ai.capabilities': {
                        'pydantic_ai.capabilities.Instrumentation': [
                            {'id': 'instrumentation', 'defer_loading': False, 'active': True}
                        ],
                        'pydantic_ai.capabilities.ToolSearch': [
                            {'id': 'tool_search', 'defer_loading': False, 'active': True}
                        ],
                    },
                    'pydantic_ai.toolsets': {},
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    },
                },
            },
            {
                'name': 'feedback: factuality',
                'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
                'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': True},
                'start_time': 5000000000,
                'end_time': 5000000000,
                'attributes': {
                    'logfire.span_type': 'annotation',
                    'logfire.level_num': 9,
                    'logfire.msg_template': 'feedback: factuality',
                    'logfire.msg': 'feedback: factuality = 0.1',
                    'code.filepath': 'test_logfire.py',
                    'code.function': 'test_feedback',
                    'code.lineno': 123,
                    'logfire.feedback.name': 'factuality',
                    'factuality': 0.1,
                    'foo': 'bar',
                    'logfire.feedback.comment': 'the agent lied',
                    'logfire.json_schema': {
                        'type': 'object',
                        'properties': {
                            'logfire.feedback.name': {},
                            'factuality': {},
                            'foo': {},
                            'logfire.feedback.comment': {},
                            'logfire.span_type': {},
                        },
                    },
                },
            },
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content,tool_error', [(True, False), (True, True), (False, False), (False, True)])
def test_include_tool_args_span_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
    tool_error: bool,
) -> None:
    """Test that tool arguments are included/excluded in span attributes based on instrumentation settings."""

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    test_model = TestModel(seed=42)
    my_agent = Agent(model=test_model, capabilities=[Instrumentation(settings=instrumentation_settings)])

    @my_agent.tool_plain
    async def add_numbers(x: int, y: int) -> int:
        """Add two numbers together."""
        if tool_error:
            raise ModelRetry('Tool error')
        return x + y

    try:
        result = my_agent.run_sync('Add 42 and 42')
        assert result.output == snapshot('{"add_numbers":84}')
    except UnexpectedModelBehavior:
        if not tool_error:
            raise  # pragma: no cover

    summary = get_logfire_summary()

    tool_attributes = next(
        attributes for attributes in summary.attributes.values() if attributes.get('gen_ai.tool.name') == 'add_numbers'
    )

    if include_content:
        if tool_error:
            assert tool_attributes == snapshot(
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'add_numbers',
                    'gen_ai.tool.call.id': IsStr(),
                    'gen_ai.tool.call.arguments': '{"x":42,"y":42}',
                    'logfire.msg': 'running tool: add_numbers',
                    'logfire.json_schema': IsJson(
                        snapshot(
                            {
                                'type': 'object',
                                'properties': {
                                    'gen_ai.tool.call.arguments': {'type': 'object'},
                                    'gen_ai.tool.call.result': {'type': 'object'},
                                    'gen_ai.tool.name': {},
                                    'gen_ai.tool.call.id': {},
                                },
                            }
                        )
                    ),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.span_type': 'span',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.tool.call.result': 'Tool error',
                    'pydantic_ai.tool.retry.cause': 'model_retry',
                    'pydantic_ai.tool.retry.attempt': 1,
                    'pydantic_ai.tool.retry.max_retries': 1,
                    'gen_ai.agent.call.id': IsStr(),
                    'logfire.level_num': 17,
                }
            )
        else:
            assert tool_attributes == snapshot(
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'add_numbers',
                    'gen_ai.tool.call.id': IsStr(),
                    'gen_ai.tool.call.arguments': '{"x":42,"y":42}',
                    'logfire.msg': 'running tool: add_numbers',
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.json_schema': IsJson(
                        snapshot(
                            {
                                'type': 'object',
                                'properties': {
                                    'gen_ai.tool.call.arguments': {'type': 'object'},
                                    'gen_ai.tool.call.result': {'type': 'object'},
                                    'gen_ai.tool.name': {},
                                    'gen_ai.tool.call.id': {},
                                },
                            }
                        )
                    ),
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'logfire.span_type': 'span',
                    'gen_ai.tool.call.result': '84',
                }
            )
    else:
        if tool_error:
            assert tool_attributes == snapshot(
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'add_numbers',
                    'gen_ai.tool.call.id': IsStr(),
                    'logfire.msg': 'running tool: add_numbers',
                    'logfire.json_schema': IsJson(
                        snapshot(
                            {
                                'type': 'object',
                                'properties': {
                                    'gen_ai.tool.name': {},
                                    'gen_ai.tool.call.id': {},
                                },
                            }
                        )
                    ),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.span_type': 'span',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'pydantic_ai.tool.retry.cause': 'model_retry',
                    'pydantic_ai.tool.retry.attempt': 1,
                    'pydantic_ai.tool.retry.max_retries': 1,
                    'logfire.level_num': 17,
                }
            )
        else:
            assert tool_attributes == snapshot(
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'add_numbers',
                    'gen_ai.tool.call.id': IsStr(),
                    'logfire.msg': 'running tool: add_numbers',
                    'logfire.json_schema': IsJson(
                        snapshot(
                            {
                                'type': 'object',
                                'properties': {
                                    'gen_ai.tool.name': {},
                                    'gen_ai.tool.call.id': {},
                                },
                            }
                        )
                    ),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.span_type': 'span',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                }
            )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
@pytest.mark.parametrize('failure_source', ['schema', 'validator'])
def test_tool_argument_validation_failure_emits_span(
    get_logfire_summary: Callable[[], LogfireSummary],
    capfire: CaptureLogfire,
    failure_source: Literal['schema', 'validator'],
    include_content: bool,
) -> None:
    """A rejected tool call emits one error span without duplicating the successful retry."""
    model_calls = 0

    def call_tool(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        if model_calls == 1:
            x: Any = 'private-invalid-value' if failure_source == 'schema' else 2
            return ModelResponse(parts=[ToolCallPart('double', {'x': x})])
        if model_calls == 2:
            return ModelResponse(parts=[ToolCallPart('double', {'x': 2})])
        return ModelResponse(parts=[TextPart('done')])

    def validate_args(ctx: RunContext[Any], x: int) -> None:
        if failure_source == 'validator' and ctx.retry == 0:
            raise ModelRetry(f'reject {x}')

    agent = Agent(
        FunctionModel(call_tool),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=include_content))],
    )
    calls: list[int] = []

    @agent.tool_plain(args_validator=validate_args)
    def double(x: int) -> int:
        calls.append(x)
        return x * 2

    agent.run_sync('Use the tool')

    tool_spans = [
        attributes
        for attributes in get_logfire_summary().attributes.values()
        if attributes.get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert calls == [2]
    assert len(tool_spans) == 2
    assert tool_spans[0]['logfire.level_num'] == 17
    assert tool_spans[0]['logfire.msg'] == 'invalid tool call: double'
    assert tool_spans[0]['pydantic_ai.tool.failure_stage'] == 'validation'
    # Recorded whether or not content is captured.
    assert {key: value for key, value in tool_spans[0].items() if '.retry.' in key} == {
        'pydantic_ai.tool.retry.cause': 'validation_error' if failure_source == 'schema' else 'model_retry',
        'pydantic_ai.tool.retry.attempt': 1,
        'pydantic_ai.tool.retry.max_retries': 1,
    }
    assert not [key for key in tool_spans[1] if '.retry.' in key]
    assert 'logfire.level_num' not in tool_spans[1]
    assert tool_spans[1]['logfire.msg'] == 'running tool: double'
    assert 'pydantic_ai.tool.failure_stage' not in tool_spans[1]
    if include_content:
        expected_error = 'int_parsing' if failure_source == 'schema' else 'reject 2'
        assert expected_error in tool_spans[0]['gen_ai.tool.call.result']
        assert tool_spans[1]['gen_ai.tool.call.result'] == '4'
    else:
        assert all('gen_ai.tool.call.result' not in span for span in tool_spans)
        assert 'private-invalid-value' not in str(capfire.exporter.exported_spans_as_dict())


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('failure_source', ['schema', 'validator'])
def test_tool_argument_validation_failure_past_the_budget_records_its_cause_alone(
    get_logfire_summary: Callable[[], LogfireSummary],
    failure_source: Literal['schema', 'validator'],
) -> None:
    """A validation failure with no retry left ends the run, so its span claims no attempt."""

    def call_tool(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        x: Any = 'not a number' if failure_source == 'schema' else 2
        return ModelResponse(parts=[ToolCallPart('double', {'x': x})])

    def validate_args(ctx: RunContext[Any], x: int) -> None:
        raise ModelRetry(f'reject {x}')

    agent = Agent(
        FunctionModel(call_tool),
        retries={'tools': 0},
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=False))],
    )

    @agent.tool_plain(args_validator=validate_args)
    def double(x: int) -> int:
        return x * 2  # pragma: no cover

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries'):
        agent.run_sync('Use the tool')

    [tool_span] = [
        attributes
        for attributes in get_logfire_summary().attributes.values()
        if attributes.get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert {key: value for key, value in tool_span.items() if '.retry.' in key} == {
        'pydantic_ai.tool.retry.cause': 'validation_error' if failure_source == 'schema' else 'model_retry'
    }


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('instrumentation_first', [True, False])
def test_recovered_tool_validation_emits_no_error_span(
    get_logfire_summary: Callable[[], LogfireSummary],
    instrumentation_first: bool,
) -> None:
    """Instrumentation observes only errors that earlier capabilities did not recover."""

    @dataclass
    class RecoverValidation(AbstractCapability[Any]):
        async def on_tool_validate_error(self, ctx: RunContext[Any], **kwargs: Any) -> Any:
            return {'x': 2}

    def call_tool(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('double', {'x': 'invalid'})])
        return ModelResponse(parts=[TextPart('done')])

    instrumentation = Instrumentation(settings=InstrumentationSettings())
    recovery = RecoverValidation()
    capabilities = [instrumentation, recovery] if instrumentation_first else [recovery, instrumentation]
    agent = Agent(FunctionModel(call_tool), capabilities=capabilities)

    @agent.tool_plain
    def double(x: int) -> int:
        return x * 2

    agent.run_sync('Use the tool')

    tool_spans = [
        attributes
        for attributes in get_logfire_summary().attributes.values()
        if attributes.get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert len(tool_spans) == 1
    assert 'logfire.level_num' not in tool_spans[0]
    assert 'pydantic_ai.tool.failure_stage' not in tool_spans[0]
    assert tool_spans[0]['gen_ai.tool.call.result'] == '4'


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_raw_mode_validation_failure_emits_span(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """Sandboxed dispatch (`handle_call(wrap_validation_errors=False)`) still emits the failure span.

    The raw exception surfaces to the dispatching code rather than the model: no retry enters
    message history at all, so the span's recorded retry prompt is a rendered description of the
    failure, not a message the model received.
    """

    def call_tool(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('dispatch', {})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(call_tool),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )

    @agent.tool_plain
    def double(x: int) -> int:
        return x * 2  # pragma: no cover — only ever dispatched with invalid args

    @agent.tool
    async def dispatch(ctx: RunContext[Any]) -> str:
        assert ctx.tool_manager is not None
        inner = ToolCallPart('double', {'x': 'invalid'}, tool_call_id='inner-call')
        with pytest.raises(ValidationError):
            await ctx.tool_manager.handle_call(inner, wrap_validation_errors=False)
        return 'validation error handled by dispatching code'

    result = agent.run_sync('go')

    tool_spans = [
        attributes
        for attributes in get_logfire_summary().attributes.values()
        if attributes.get('gen_ai.operation.name') == 'execute_tool'
    ]
    failure_spans = [span for span in tool_spans if span.get('pydantic_ai.tool.failure_stage') == 'validation']
    assert len(failure_spans) == 1
    assert failure_spans[0]['logfire.level_num'] == 17
    assert failure_spans[0]['logfire.msg'] == 'invalid tool call: double'
    assert not any(
        isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        for message in result.all_messages()
        for part in message.parts
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_tool_failed_span_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    """A tool raising `ToolFailed` records the failure as the tool result on the span, like `ModelRetry`.

    Parallel to the retry case in `test_include_tool_args_span_attributes`: the model-visible failure
    message is recorded as `gen_ai.tool.call.result` when content is included (with no "Fix the errors
    and try again." suffix, since it's a failure rather than a retry), and excluded when content is off.
    """
    my_agent = Agent(
        model=TestModel(seed=42),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=include_content))],
    )

    @my_agent.tool_plain
    async def add_numbers(x: int, y: int) -> int:
        """Add two numbers together."""
        raise ToolFailed('numbers service unavailable')

    my_agent.run_sync('Add 42 and 42')

    summary = get_logfire_summary()
    tool_attributes = next(
        attributes for attributes in summary.attributes.values() if attributes.get('gen_ai.tool.name') == 'add_numbers'
    )

    # Guards the documented "traced as an error in telemetry" behavior for `ToolFailed`
    # (level 17 = error); this goes through a different branch than `ModelRetry`'s, so it
    # isn't covered by the retry test. `level_num` is fine here — this file inspects the
    # Logfire-captured view of the spans.
    assert tool_attributes['logfire.level_num'] == 17
    if include_content:
        assert tool_attributes.get('gen_ai.tool.call.result') == 'numbers service unavailable'
    else:
        assert 'gen_ai.tool.call.result' not in tool_attributes


class WeatherInfo(BaseModel):
    temperature: float
    description: str


def get_weather_info(city: str) -> WeatherInfo:
    return WeatherInfo(temperature=28.7, description='sunny')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [
        True,
        False,
        deprecated_instrumentation_settings(version=2),
        deprecated_instrumentation_settings(version=3),
    ],
)
def test_logfire_output_function_v2_v3(
    get_logfire_summary: Callable[[], LogfireSummary],
    instrument: InstrumentationSettings | bool,
) -> None:
    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    capabilities = (
        [
            Instrumentation(
                settings=instrument if isinstance(instrument, InstrumentationSettings) else InstrumentationSettings()
            )
        ]
        if instrument
        else []
    )
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=capabilities)
    result = my_agent.run_sync('Mexico City', output_type=get_weather_info)
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    if isinstance(instrument, InstrumentationSettings) and instrument.version == 2:
        [output_function_attributes] = [
            attributes
            for attributes in summary.attributes.values()
            if attributes.get('gen_ai.tool.name') == 'final_result'
            and 'output function' in attributes.get('logfire.msg', '')
        ]
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'chat function:call_tool:', 'message': 'chat function:call_tool:'},
                        {
                            'id': 2,
                            'name': 'running output function',
                            'message': 'running output function: final_result',
                        },
                    ],
                }
            ]
        )
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'logfire.msg': 'running output function: final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'tool_arguments': {'type': 'object'},
                                'tool_response': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'tool_arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'tool_response': '{"temperature":28.7,"description":"sunny"}',
            }
        )

    elif instrument is True or isinstance(instrument, InstrumentationSettings) and instrument.version == 3:
        [output_function_attributes] = [
            attributes
            for attributes in summary.attributes.values()
            if attributes.get('gen_ai.tool.name') == 'final_result'
            and 'output function' in attributes.get('logfire.msg', '')
        ]
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'chat function:call_tool:', 'message': 'chat function:call_tool:'},
                        {
                            'id': 2,
                            'name': 'execute_tool final_result',
                            'message': 'running output function: final_result',
                        },
                    ],
                }
            ]
        )
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'logfire.msg': 'running output function: final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert summary.traces == snapshot([])
        assert summary.attributes == snapshot({})


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_function_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('Mexico City', output_type=get_weather_info)
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    # Find the output function span attributes
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'final_result'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_function_with_run_context_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    def get_weather_with_ctx(ctx: RunContext, city: str) -> WeatherInfo:
        assert ctx is not None
        return WeatherInfo(temperature=28.7, description='sunny')

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('Mexico City', output_type=get_weather_with_ctx)
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    # Find the output function span attributes
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'final_result'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_function_with_retry_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    def get_weather_with_retry(city: str) -> WeatherInfo:
        if city != 'Mexico City':
            from pydantic_ai import ModelRetry

            raise ModelRetry('City not found, I only know Mexico City')
        return WeatherInfo(temperature=28.7, description='sunny')

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        if len(messages) == 1:
            args_json = '{"city": "New York City"}'
        else:
            args_json = '{"city": "Mexico City"}'

        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('New York City', output_type=get_weather_with_retry)
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    output_function_attributes = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'final_result'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            [
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'final_result',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: final_result',
                    'gen_ai.tool.call.id': IsStr(),
                    'gen_ai.tool.call.arguments': '"New York City"',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.call.arguments":{"type":"object"},"gen_ai.tool.call.result":{"type":"object"},"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                    'logfire.span_type': 'span',
                    'pydantic_ai.tool.retry.cause': 'model_retry',
                    'pydantic_ai.tool.retry.attempt': 1,
                    'pydantic_ai.tool.retry.max_retries': 1,
                    'logfire.level_num': 17,
                },
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'final_result',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: final_result',
                    'gen_ai.tool.call.id': IsStr(),
                    'gen_ai.tool.call.arguments': '"Mexico City"',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.call.arguments":{"type":"object"},"gen_ai.tool.call.result":{"type":"object"},"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                    'logfire.span_type': 'span',
                    'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
                },
            ]
        )
    else:
        assert output_function_attributes == snapshot(
            [
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'final_result',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: final_result',
                    'gen_ai.tool.call.id': IsStr(),
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                    'logfire.span_type': 'span',
                    'pydantic_ai.tool.retry.cause': 'model_retry',
                    'pydantic_ai.tool.retry.attempt': 1,
                    'pydantic_ai.tool.retry.max_retries': 1,
                    'logfire.level_num': 17,
                },
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'final_result',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: final_result',
                    'gen_ai.tool.call.id': IsStr(),
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.name":{},"gen_ai.tool.call.id":{}}}',
                    'logfire.span_type': 'span',
                },
            ]
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_function_with_custom_tool_name_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    from pydantic_ai.output import ToolOutput

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('Mexico City', output_type=ToolOutput(get_weather_info, name='get_weather'))
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    # Find the output function span attributes with custom tool name
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'get_weather'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'get_weather',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.msg': 'running output function: get_weather',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'get_weather',
                'gen_ai.tool.call.id': IsStr(),
                'logfire.msg': 'running output function: get_weather',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot({'type': 'object', 'properties': {'gen_ai.tool.name': {}, 'gen_ai.tool.call.id': {}}})
                ),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_bound_instance_method_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    class Weather(BaseModel):
        temperature: float
        description: str

        def get_weather(self, city: str):
            return self

    weather = Weather(temperature=28.7, description='sunny')

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('Mexico City', output_type=weather.get_weather)
    assert result.output == Weather(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    # Find the output function span attributes
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'final_result'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot({'type': 'object', 'properties': {'gen_ai.tool.name': {}, 'gen_ai.tool.call.id': {}}})
                ),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_bound_instance_method_with_run_context_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    class Weather(BaseModel):
        temperature: float
        description: str

        def get_weather(self, ctx: RunContext, city: str):
            assert ctx is not None
            return self

    weather = Weather(temperature=28.7, description='sunny')

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('Mexico City', output_type=weather.get_weather)
    assert result.output == Weather(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    # Find the output function span attributes
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'final_result'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot({'type': 'object', 'properties': {'gen_ai.tool.name': {}, 'gen_ai.tool.call.id': {}}})
                ),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_async_function_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    """Test logfire attributes for async output function types."""

    async def get_weather_async(city: str) -> WeatherInfo:
        return WeatherInfo(temperature=28.7, description='sunny')

    def call_tool(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None
        args_json = '{"city": "Mexico City"}'
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args_json)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('Mexico City', output_type=get_weather_async)
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    # Find the output function span attributes
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('gen_ai.tool.name') == 'final_result'
        and 'output function' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'gen_ai.conversation.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                                'gen_ai.tool.call.id': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"Mexico City"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'final_result',
                'gen_ai.tool.call.id': IsStr(),
                'logfire.msg': 'running output function: final_result',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot({'type': 'object', 'properties': {'gen_ai.tool.name': {}, 'gen_ai.tool.call.id': {}}})
                ),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


def upcase_text(text: str) -> str:
    """Convert text to uppercase."""
    return text.upper()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_text_output_function_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    """Test logfire attributes for TextOutput functions (TextOutputProcessor)."""

    def call_text_response(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Return a plain text response (not a tool call)
        from pydantic_ai import TextPart

        return ModelResponse(parts=[TextPart(content='hello world')])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(
        model=FunctionModel(call_text_response), capabilities=[Instrumentation(settings=instrumentation_settings)]
    )

    result = my_agent.run_sync('Say hello', output_type=TextOutput(upcase_text))
    assert result.output == 'HELLO WORLD'

    summary = get_logfire_summary()

    # Find the text output function span attributes
    [text_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if 'running output function: upcase_text' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert text_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'upcase_text',
                'logfire.msg': 'running output function: upcase_text',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"hello world"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': 'HELLO WORLD',
            }
        )
    else:
        assert text_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'upcase_text',
                'logfire.msg': 'running output function: upcase_text',
                'logfire.json_schema': IsJson(snapshot({'type': 'object', 'properties': {'gen_ai.tool.name': {}}})),
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'my_agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_prompted_output_function_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    """Test that spans are created for PromptedOutput functions with appropriate attributes."""

    def upcase_text(text: str) -> str:
        return text.upper()

    call_count = 0

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        # Simulate the model returning JSON that will be parsed and used to call the function
        return ModelResponse(parts=[TextPart(content='{"text": "hello world"}')])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    agent = Agent(
        model=FunctionModel(call_tool),
        capabilities=[Instrumentation(settings=instrumentation_settings)],
        output_type=PromptedOutput(upcase_text),
    )

    result = agent.run_sync('test')

    # Check that the function was called and returned the expected result
    assert result.output == 'HELLO WORLD'
    assert call_count == 1

    summary = get_logfire_summary()

    # Find the output function span attributes
    [output_function_attributes] = [
        attributes
        for attributes in summary.attributes.values()
        if attributes.get('logfire.msg', '').startswith('running output function: upcase_text')
    ]

    if include_content:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'upcase_text',
                'logfire.msg': 'running output function: upcase_text',
                'gen_ai.conversation.id': IsStr(),
                'logfire.json_schema': IsJson(
                    snapshot(
                        {
                            'type': 'object',
                            'properties': {
                                'gen_ai.tool.call.arguments': {'type': 'object'},
                                'gen_ai.tool.call.result': {'type': 'object'},
                                'gen_ai.tool.name': {},
                            },
                        }
                    )
                ),
                'gen_ai.tool.call.arguments': '"hello world"',
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'gen_ai.tool.call.result': 'HELLO WORLD',
            }
        )
    else:
        assert output_function_attributes == snapshot(
            {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'upcase_text',
                'logfire.msg': 'running output function: upcase_text',
                'logfire.json_schema': IsJson(snapshot({'type': 'object', 'properties': {'gen_ai.tool.name': {}}})),
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
            }
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_output_type_text_output_function_with_retry_logfire_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
    include_content: bool,
) -> None:
    def get_weather_with_retry(ctx: RunContext, city: str) -> WeatherInfo:
        assert ctx is not None
        if city != 'Mexico City':
            from pydantic_ai import ModelRetry

            raise ModelRetry('City not found, I only know Mexico City')
        return WeatherInfo(temperature=28.7, description='sunny')

    def call_tool(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert info.output_tools is not None

        if len(messages) == 1:
            city = 'New York City'
        else:
            city = 'Mexico City'

        return ModelResponse(parts=[TextPart(content=city)])

    instrumentation_settings = InstrumentationSettings(include_content=include_content)
    my_agent = Agent(model=FunctionModel(call_tool), capabilities=[Instrumentation(settings=instrumentation_settings)])

    result = my_agent.run_sync('New York City', output_type=TextOutput(get_weather_with_retry))
    assert result.output == WeatherInfo(temperature=28.7, description='sunny')

    summary = get_logfire_summary()

    text_function_attributes = [
        attributes
        for attributes in summary.attributes.values()
        if 'running output function: get_weather_with_retry' in attributes.get('logfire.msg', '')
    ]

    if include_content:
        assert text_function_attributes == snapshot(
            [
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'get_weather_with_retry',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: get_weather_with_retry',
                    'gen_ai.tool.call.arguments': '"New York City"',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.call.arguments":{"type":"object"},"gen_ai.tool.call.result":{"type":"object"},"gen_ai.tool.name":{}}}',
                    'logfire.span_type': 'span',
                    'pydantic_ai.output.retry.cause': 'model_retry',
                    'pydantic_ai.output.retry.attempt': 1,
                    'pydantic_ai.output.retry.max_retries': 1,
                    'logfire.level_num': 17,
                },
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'get_weather_with_retry',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: get_weather_with_retry',
                    'gen_ai.tool.call.arguments': '"Mexico City"',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.call.arguments":{"type":"object"},"gen_ai.tool.call.result":{"type":"object"},"gen_ai.tool.name":{}}}',
                    'logfire.span_type': 'span',
                    'gen_ai.tool.call.result': '{"temperature":28.7,"description":"sunny"}',
                },
            ]
        )
    else:
        assert text_function_attributes == snapshot(
            [
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'get_weather_with_retry',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: get_weather_with_retry',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.name":{}}}',
                    'logfire.span_type': 'span',
                    'pydantic_ai.output.retry.cause': 'model_retry',
                    'pydantic_ai.output.retry.attempt': 1,
                    'pydantic_ai.output.retry.max_retries': 1,
                    'logfire.level_num': 17,
                },
                {
                    'gen_ai.operation.name': 'execute_tool',
                    'gen_ai.tool.name': 'get_weather_with_retry',
                    'gen_ai.agent.name': 'my_agent',
                    'gen_ai.agent.call.id': IsStr(),
                    'gen_ai.conversation.id': IsStr(),
                    'logfire.msg': 'running output function: get_weather_with_retry',
                    'logfire.json_schema': '{"type":"object","properties":{"gen_ai.tool.name":{}}}',
                    'logfire.span_type': 'span',
                },
            ]
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
def test_static_function_instructions_in_agent_run_span(
    get_logfire_summary: Callable[[], LogfireSummary], instrument: InstrumentationSettings
) -> None:
    @dataclass
    class MyOutput:
        content: str

    my_agent = Agent(model=TestModel(), capabilities=[Instrumentation(settings=instrument)])

    @my_agent.instructions
    def instructions():
        return 'Here are some instructions'

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == MyOutput(content='a')

    summary = get_logfire_summary()
    chat_span_attributes = summary.attributes[1]
    if instrument.version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )

    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': '{"content":"a"}',
            'gen_ai.aggregated_usage.input_tokens': 51,
            'gen_ai.aggregated_usage.output_tokens': 5,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'arguments': {'content': 'a'},
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'result': 'Final result processed.',
                                }
                            ],
                        },
                    ]
                )
            ),
            'gen_ai.system_instructions': '[{"type":"text","content":"Here are some instructions"}]',
            'pydantic_ai.instructions': '[{"source":null,"name":null,"dynamic":true}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )

    assert chat_span_attributes['gen_ai.input.messages'] == IsJson(
        snapshot([{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}])
    )
    assert chat_span_attributes['gen_ai.output.messages'] == IsJson(
        snapshot(
            [
                {
                    'role': 'assistant',
                    'parts': [
                        {
                            'type': 'tool_call',
                            'id': IsStr(),
                            'name': 'final_result',
                            'arguments': {'content': 'a'},
                        }
                    ],
                }
            ]
        )
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_records_history_instructions_when_before_run_fails(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    class FailBeforeRun(AbstractCapability[Any]):
        async def before_run(self, ctx: RunContext[Any]) -> None:
            raise RuntimeError('boom')

    agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), FailBeforeRun()],
    )

    with pytest.raises(RuntimeError, match='boom'):
        agent.run_sync(
            'Hello',
            message_history=[
                ModelRequest(
                    parts=[UserPromptPart(content='Hi')],
                    instructions='Instructions from history',
                    timestamp=IsDatetime(),
                ),
                ModelResponse(parts=[TextPart(content='Hello')]),
            ],
        )

    summary = get_logfire_summary()
    assert summary.traces == snapshot([{'id': 0, 'name': 'invoke_agent agent', 'message': 'agent run'}])
    assert summary.attributes[0]['gen_ai.system_instructions'] == snapshot(
        '[{"type":"text","content":"Instructions from history"}]'
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
@pytest.mark.moves_cache_prefix(reason=INSTRUCTIONS_CHANGE_MID_RUN)
def test_dynamic_function_instructions_in_agent_run_span(
    get_logfire_summary: Callable[[], LogfireSummary], instrument: InstrumentationSettings
) -> None:
    @dataclass
    class MyOutput:
        content: str

    my_agent = Agent(model=TestModel(), capabilities=[Instrumentation(settings=instrument)])

    @my_agent.instructions
    def instructions(ctx: RunContext):
        return f'This is step {ctx.run_step}'

    @my_agent.tool_plain
    def my_tool() -> str:
        return 'This is a tool call'

    result = my_agent.run_sync('Hello', output_type=MyOutput)
    assert result.output == MyOutput(content='a')

    summary = get_logfire_summary()
    chat_span_attributes = summary.attributes[1]
    if instrument.version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'chat test', 'message': 'chat test'},
                        {'id': 2, 'name': 'running tool', 'message': 'running tool: my_tool'},
                        {'id': 3, 'name': 'chat test', 'message': 'chat test'},
                    ],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [
                        {'id': 1, 'name': 'chat test', 'message': 'chat test'},
                        {'id': 2, 'name': 'execute_tool my_tool', 'message': 'running tool: my_tool'},
                        {'id': 3, 'name': 'chat test', 'message': 'chat test'},
                    ],
                }
            ]
        )

    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': '{"content":"a"}',
            'gen_ai.aggregated_usage.input_tokens': 107,
            'gen_ai.aggregated_usage.output_tokens': 9,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': 'pyd_ai_tool_call_id__my_tool',
                                    'name': 'my_tool',
                                    'arguments': {},
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': 'pyd_ai_tool_call_id__my_tool',
                                    'name': 'my_tool',
                                    'result': 'This is a tool call',
                                }
                            ],
                        },
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'arguments': {'content': 'a'},
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'result': 'Final result processed.',
                                }
                            ],
                        },
                    ]
                )
            ),
            'gen_ai.system_instructions': '[{"type":"text","content":"This is step 2"}]',
            'pydantic_ai.instructions': '[{"source":null,"name":null,"dynamic":true}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'pydantic_ai.variable_instructions': True,
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'pydantic_ai.variable_instructions': {},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )

    assert chat_span_attributes['gen_ai.input.messages'] == IsJson(
        snapshot([{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}])
    )
    assert chat_span_attributes['gen_ai.output.messages'] == IsJson(
        snapshot(
            [
                {
                    'role': 'assistant',
                    'parts': [
                        {
                            'type': 'tool_call',
                            'id': IsStr(),
                            'name': 'my_tool',
                            'arguments': {},
                        }
                    ],
                }
            ]
        )
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
def test_function_instructions_with_history_in_agent_run_span(
    get_logfire_summary: Callable[[], LogfireSummary], instrument: InstrumentationSettings
) -> None:
    @dataclass
    class MyOutput:
        content: str

    my_agent = Agent(model=TestModel(), capabilities=[Instrumentation(settings=instrument)])

    @my_agent.instructions
    def instructions(ctx: RunContext):
        return 'Instructions for the current agent run'

    result = my_agent.run_sync(
        'Hello',
        message_history=[
            ModelRequest(
                parts=[UserPromptPart(content='Hi')],
                instructions='Instructions from a previous agent run',
                timestamp=IsDatetime(),
            ),
            ModelResponse(parts=[TextPart(content='Hello')]),
        ],
        output_type=MyOutput,
    )
    assert result.output == MyOutput(content='a')

    summary = get_logfire_summary()
    chat_span_attributes = summary.attributes[1]
    if instrument.version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )

    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': '{"content":"a"}',
            'gen_ai.aggregated_usage.input_tokens': 52,
            'gen_ai.aggregated_usage.output_tokens': 6,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hi'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {
                            'role': 'assistant',
                            'parts': [
                                {
                                    'type': 'tool_call',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'arguments': {'content': 'a'},
                                }
                            ],
                        },
                        {
                            'role': 'user',
                            'parts': [
                                {
                                    'type': 'tool_call_response',
                                    'id': IsStr(),
                                    'name': 'final_result',
                                    'result': 'Final result processed.',
                                }
                            ],
                        },
                    ]
                )
            ),
            'pydantic_ai.new_message_index': 2,
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'gen_ai.system_instructions': '[{"type":"text","content":"Instructions for the current agent run"}]',
            'pydantic_ai.instructions': '[{"source":null,"name":null,"dynamic":true}]',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'pydantic_ai.new_message_index': {},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )

    assert chat_span_attributes['gen_ai.input.messages'] == IsJson(
        snapshot(
            [
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hi'}]},
                {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
            ]
        )
    )
    assert chat_span_attributes['gen_ai.output.messages'] == IsJson(
        snapshot(
            [
                {
                    'role': 'assistant',
                    'parts': [
                        {
                            'type': 'tool_call',
                            'id': IsStr(),
                            'name': 'final_result',
                            'arguments': {'content': 'a'},
                        }
                    ],
                }
            ]
        )
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'instrument',
    [deprecated_instrumentation_settings(version=2), deprecated_instrumentation_settings(version=3)],
)
async def test_run_stream(
    get_logfire_summary: Callable[[], LogfireSummary], instrument: InstrumentationSettings
) -> None:
    my_agent = Agent(model=TestModel(), capabilities=[Instrumentation(settings=instrument)])

    @my_agent.instructions
    def instructions(ctx: RunContext):
        return 'Instructions for the current agent run'

    async with my_agent.run_stream('Hello') as stream:
        async for _ in stream.stream_output():
            pass

    summary = get_logfire_summary()
    chat_span_attributes = summary.attributes[1]
    if instrument.version == 2:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'agent run',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )
    else:
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent my_agent',
                    'message': 'my_agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )

    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': 'success (no tool calls)',
            'gen_ai.aggregated_usage.input_tokens': 51,
            'gen_ai.aggregated_usage.output_tokens': 4,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'success (no tool calls)'}]},
                    ]
                )
            ),
            'gen_ai.system_instructions': '[{"type":"text","content":"Instructions for the current agent run"}]',
            'pydantic_ai.instructions': '[{"source":null,"name":null,"dynamic":true}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )

    assert chat_span_attributes['gen_ai.input.messages'] == IsJson(
        snapshot([{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}])
    )
    assert chat_span_attributes['gen_ai.output.messages'] == IsJson(
        snapshot(
            [
                {
                    'role': 'assistant',
                    'parts': [{'type': 'text', 'content': 'success (no tool calls)'}],
                }
            ]
        )
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_stream_sync(get_logfire_summary: Callable[[], LogfireSummary]) -> None:
    my_agent = Agent(model=TestModel(), capabilities=[Instrumentation()])

    @my_agent.instructions
    def instructions(ctx: RunContext):
        return 'Instructions for the current agent run'

    with my_agent.run_stream_sync('Hello') as stream:
        for _ in stream.stream_output():
            pass

    summary = get_logfire_summary()
    # The `chat` span is correctly nested under the agent run span (not orphaned).
    assert summary.traces == snapshot(
        [
            {
                'id': 0,
                'name': 'invoke_agent my_agent',
                'message': 'my_agent run',
                'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
            }
        ]
    )
    # The agent run span's end attributes (all_messages, final_result, usage) are all populated.
    assert summary.attributes[0] == snapshot(
        {
            'model_name': 'test',
            'agent_name': 'my_agent',
            'gen_ai.agent.name': 'my_agent',
            'gen_ai.agent.call.id': IsStr(),
            'gen_ai.conversation.id': IsStr(),
            'gen_ai.operation.name': 'invoke_agent',
            'logfire.msg': 'my_agent run',
            'logfire.span_type': 'span',
            'final_result': 'success (no tool calls)',
            'gen_ai.aggregated_usage.input_tokens': 51,
            'gen_ai.aggregated_usage.output_tokens': 4,
            'pydantic_ai.all_messages': IsJson(
                snapshot(
                    [
                        {'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]},
                        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'success (no tool calls)'}]},
                    ]
                )
            ),
            'gen_ai.system_instructions': '[{"type":"text","content":"Instructions for the current agent run"}]',
            'pydantic_ai.instructions': '[{"source":null,"name":null,"dynamic":true}]',
            'pydantic_ai.capabilities': '{"pydantic_ai.capabilities.Instrumentation":[{"id":"instrumentation","defer_loading":false,"active":true}],"pydantic_ai.capabilities.ToolSearch":[{"id":"tool_search","defer_loading":false,"active":true}]}',
            'pydantic_ai.toolsets': '{}',
            'logfire.json_schema': IsJson(
                snapshot(
                    {
                        'type': 'object',
                        'properties': {
                            'pydantic_ai.all_messages': {'type': 'array'},
                            'gen_ai.system_instructions': {'type': 'array'},
                            'pydantic_ai.instructions': {'type': 'array'},
                            'pydantic_ai.capabilities': {'type': 'object'},
                            'pydantic_ai.toolsets': {'type': 'object'},
                            'final_result': {'type': 'object'},
                        },
                    }
                )
            ),
        }
    )


def _get_tool_span(capfire: CaptureLogfire) -> dict[str, Any]:
    """Get the completed tool span from exported spans."""
    spans = strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True))
    tool_span = next(
        s for s in spans if s['attributes'].get('logfire.span_type') == 'span' and 'tool' in s['name'].lower()
    )
    return tool_span


def _get_spans(capfire: CaptureLogfire) -> list[dict[str, Any]]:
    return strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True))


def _assert_span_ok_without_exception(span: dict[str, Any]) -> None:
    assert 'logfire.level_num' not in span['attributes']
    assert 'events' not in span


def _assert_span_recorded_exception(
    span: dict[str, Any], exception_type: str, message: str, *, escaped: bool = True
) -> None:
    assert span['attributes']['logfire.level_num'] == 17
    [event] = span['events']
    assert event['name'] == 'exception'
    assert event['attributes']['exception.type'] == exception_type
    assert event['attributes']['exception.message'] == message
    assert event['attributes']['exception.escaped'] == str(escaped)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_span_records_after_hook_transformed_result(capfire: CaptureLogfire) -> None:
    class TransformToolResult(AbstractCapability[Any]):
        async def after_tool_execute(
            self,
            ctx: RunContext[Any],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, Any],
            result: Any,
        ) -> Any:
            return {'transformed': result}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    assert part.content == {'transformed': 2}
                    return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 1}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), TransformToolResult()],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        return x + 1

    assert agent.run_sync('Hello').output == 'done'
    tool_span = _get_tool_span(capfire)
    assert tool_span['attributes']['gen_ai.tool.call.result'] == {'transformed': 2}
    _assert_span_ok_without_exception(tool_span)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_span_ok_when_on_tool_execute_error_recovers(capfire: CaptureLogfire) -> None:
    class RecoverToolError(AbstractCapability[Any]):
        async def on_tool_execute_error(
            self,
            ctx: RunContext[Any],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, Any],
            error: Exception,
        ) -> Any:
            return {'recovered': str(error)}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        for message in messages:
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    assert part.content == {'recovered': 'tool failed'}
                    return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RecoverToolError()],
    )

    @agent.tool_plain
    def my_tool() -> str:
        raise RuntimeError('tool failed')

    assert agent.run_sync('Hello').output == 'done'
    tool_span = _get_tool_span(capfire)
    assert tool_span['attributes']['gen_ai.tool.call.result'] == {'recovered': 'tool failed'}
    _assert_span_ok_without_exception(tool_span)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_span_error_when_after_tool_execute_raises_model_retry(capfire: CaptureLogfire) -> None:
    @dataclass
    class RetryToolResult(AbstractCapability[Any]):
        retried: bool = False

        async def after_tool_execute(
            self,
            ctx: RunContext[Any],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, Any],
            result: Any,
        ) -> Any:
            if not self.retried:
                self.retried = True
                raise ModelRetry('reject tool result')
            return result

    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id=f'call-{call_count}')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RetryToolResult()],
    )

    @agent.tool_plain
    def my_tool() -> str:
        return 'tool result'

    assert agent.run_sync('Hello').output == 'done'
    tool_spans = [span for span in _get_spans(capfire) if span['name'].startswith('execute_tool my_tool')]
    assert len(tool_spans) == 2
    assert 'gen_ai.tool.call.result' not in tool_spans[0]['attributes']
    _assert_span_recorded_exception(tool_spans[0], 'pydantic_ai.exceptions.ModelRetry', 'reject tool result')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_span_error_when_before_tool_execute_raises(capfire: CaptureLogfire) -> None:
    class FailBeforeTool(AbstractCapability[Any]):
        async def before_tool_execute(
            self,
            ctx: RunContext[Any],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, Any],
        ) -> dict[str, Any]:
            raise RuntimeError('before tool failed')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), FailBeforeTool()],
    )

    @agent.tool_plain
    def my_tool() -> str:  # pragma: no cover
        return 'tool result'

    with pytest.raises(RuntimeError, match='before tool failed'):
        agent.run_sync('Hello')
    tool_span = _get_tool_span(capfire)
    assert 'gen_ai.tool.call.result' not in tool_span['attributes']
    _assert_span_recorded_exception(tool_span, 'RuntimeError', 'before tool failed')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_chat_span_ok_when_on_model_request_error_recovers(capfire: CaptureLogfire) -> None:
    class RecoverModelError(AbstractCapability[Any]):
        async def on_model_request_error(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            error: Exception,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart(f'recovered: {error}')], model_name=request_context.model.model_name)

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('provider failed')

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RecoverModelError()],
    )
    assert agent.run_sync('Hello').output == 'recovered: provider failed'

    [chat_span] = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert chat_span['attributes']['gen_ai.output.messages'] == [
        {'role': 'assistant', 'parts': [{'type': 'text', 'content': 'recovered: provider failed'}]}
    ]
    _assert_span_ok_without_exception(chat_span)


class _PassModelRequestErrorOn(AbstractCapability[Any]):
    async def on_model_request_error(
        self, ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
    ) -> ModelResponse:
        raise error


async def _stream_fails_as_it_opens(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    raise ModelHTTPError(503, 'model', body='overloaded')
    yield  # pragma: no cover


async def _stream_fails_after_first_chunk(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield 'partial '
    raise ModelHTTPError(503, 'model', body='overloaded')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('stream_function', [_stream_fails_as_it_opens, _stream_fails_after_first_chunk])
@pytest.mark.parametrize('error_hook', [False, True])
async def test_chat_span_records_streamed_model_error(
    capfire: CaptureLogfire,
    stream_function: Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str]],
    error_hook: bool,
) -> None:
    """A streamed request whose model stream fails marks its `chat` span as a request that isn't streamed does.

    The stream's error surfaces in the task consuming it, which then cancels the task holding the span. Without an
    `on_model_request_error` hook the stream is opened by its first pull, so a failure to open it surfaces there too;
    with one, the stream is opened before it's handed over, and a failure to open it reaches the span directly.

    This is not a VCR test: a provider can't be made to fail a stream on cue, as it opens or after its first chunk,
    and what the spans record of the failure doesn't depend on which provider failed.
    """
    capabilities: list[AbstractCapability[Any]] = [Instrumentation(settings=InstrumentationSettings())]
    if error_hook:
        capabilities.append(_PassModelRequestErrorOn())
    agent = Agent(FunctionModel(stream_function=stream_function), capabilities=capabilities)

    with pytest.raises(ModelHTTPError, match='overloaded'):
        async with agent.run_stream('Hello') as result:
            async for _ in result.stream_text(debounce_by=None):
                pass

    spans = _get_spans(capfire)
    [chat_span] = [span for span in spans if span['name'].startswith('chat ')]
    [run_span] = [span for span in spans if span['name'].startswith('invoke_agent ')]
    message = 'status_code: 503, model_name: model, body: overloaded'
    _assert_span_recorded_exception(chat_span, 'pydantic_ai.exceptions.ModelHTTPError', message, escaped=False)
    _assert_span_recorded_exception(run_span, 'pydantic_ai.exceptions.ModelHTTPError', message, escaped=False)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('recovered', [False, True])
async def test_chat_span_ok_when_stream_consumer_raises(capfire: CaptureLogfire, recovered: bool) -> None:
    """An error the code consuming a healthy stream raises is the run's, not the model request's.

    `recovered` streams a response an `on_model_request_error` hook recovered, replayed in place of the model's stream.

    This is not a VCR test: the error is the consumer's, which a recorded provider response wouldn't change.
    """

    class RecoverModelError(AbstractCapability[Any]):
        async def on_model_request_error(
            self, ctx: RunContext[Any], *, request_context: ModelRequestContext, error: Exception
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart('recovered')])

    async def stream_function(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        if recovered:
            raise ModelHTTPError(503, 'model', body='overloaded')
        yield 'partial '
        yield 'rest'  # pragma: no cover

    capabilities: list[AbstractCapability[Any]] = [Instrumentation(settings=InstrumentationSettings())]
    if recovered:
        capabilities.append(RecoverModelError())
    agent = Agent(FunctionModel(stream_function=stream_function), capabilities=capabilities)

    with pytest.raises(RuntimeError, match='consumer failed'):
        async with agent.run_stream('Hello') as result:
            async for _ in result.stream_text(debounce_by=None):
                raise RuntimeError('consumer failed')

    spans = _get_spans(capfire)
    [chat_span] = [span for span in spans if span['name'].startswith('chat ')]
    [run_span] = [span for span in spans if span['name'].startswith('invoke_agent ')]
    _assert_span_ok_without_exception(chat_span)
    _assert_span_recorded_exception(run_span, 'RuntimeError', 'consumer failed', escaped=False)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_chat_span_records_streamed_model_error_the_consumer_replaced(capfire: CaptureLogfire) -> None:
    """The `chat` span records the model stream's error even when the consumer raises another one in its place.

    This is not a VCR test: a provider can't be made to fail a stream on cue after its first chunk.
    """
    agent = Agent(
        FunctionModel(stream_function=_stream_fails_after_first_chunk),
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )

    with pytest.raises(RuntimeError, match='consumer failed'):
        async with agent.run_stream('Hello') as result:
            try:
                async for _ in result.stream_text(debounce_by=None):
                    pass
            except ModelHTTPError as e:
                raise RuntimeError('consumer failed') from e

    spans = _get_spans(capfire)
    [chat_span] = [span for span in spans if span['name'].startswith('chat ')]
    [run_span] = [span for span in spans if span['name'].startswith('invoke_agent ')]
    _assert_span_recorded_exception(
        chat_span,
        'pydantic_ai.exceptions.ModelHTTPError',
        'status_code: 503, model_name: model, body: overloaded',
        escaped=False,
    )
    _assert_span_recorded_exception(run_span, 'RuntimeError', 'consumer failed', escaped=False)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_chat_span_usage_comes_from_provider_response_before_after_hook_replacement(
    capfire: CaptureLogfire,
) -> None:
    class ReplaceResponse(AbstractCapability[Any]):
        async def after_model_request(
            self,
            ctx: RunContext[Any],
            *,
            request_context: ModelRequestContext,
            response: ModelResponse,
        ) -> ModelResponse:
            return ModelResponse(parts=[TextPart('replacement')], usage=RequestUsage())

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('provider output')], usage=RequestUsage(input_tokens=7, output_tokens=3))

    result = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), ReplaceResponse()],
    ).run_sync('Hello')

    assert result.output == 'replacement'
    [chat_span] = [span for span in _get_spans(capfire) if span['name'].startswith('chat ')]
    assert chat_span['attributes']['gen_ai.usage.input_tokens'] == 7
    assert chat_span['attributes']['gen_ai.usage.output_tokens'] == 3


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_output_function_span_ok_when_on_output_process_error_recovers(capfire: CaptureLogfire) -> None:
    class RecoverOutputError(AbstractCapability[Any]):
        async def on_output_process_error(
            self,
            ctx: RunContext[Any],
            *,
            output_context: OutputContext,
            output: Any,
            error: Exception,
        ) -> Any:
            return {'recovered': str(error)}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('model output')])

    def output_function(value: str) -> str:
        raise RuntimeError(f'cannot process {value}')

    agent = Agent(
        FunctionModel(model_fn),
        output_type=TextOutput(output_function),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RecoverOutputError()],
    )
    assert agent.run_sync('Hello').output == {'recovered': 'cannot process model output'}

    output_span = _get_tool_span(capfire)
    assert output_span['attributes']['gen_ai.tool.call.result'] == {'recovered': 'cannot process model output'}
    _assert_span_ok_without_exception(output_span)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_output_function_span_error_when_after_output_process_raises_model_retry(
    capfire: CaptureLogfire,
) -> None:
    @dataclass
    class RetryOutputResult(AbstractCapability[Any]):
        retried: bool = False

        async def after_output_process(
            self, ctx: RunContext[Any], *, output_context: OutputContext, output: Any
        ) -> Any:
            if not self.retried:
                self.retried = True
                raise ModelRetry('reject output result')
            return output

    call_count = 0

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        return ModelResponse(parts=[TextPart(f'model output {call_count}')])

    def output_function(value: str) -> str:
        return value.upper()

    agent = Agent(
        FunctionModel(model_fn),
        output_type=TextOutput(output_function),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RetryOutputResult()],
    )
    assert agent.run_sync('Hello').output == 'MODEL OUTPUT 2'

    output_spans = [span for span in _get_spans(capfire) if span['name'].startswith('execute_tool output_function')]
    assert len(output_spans) == 2
    assert 'gen_ai.tool.call.result' not in output_spans[0]['attributes']
    _assert_span_recorded_exception(output_spans[0], 'pydantic_ai.exceptions.ModelRetry', 'reject output result')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_ok_when_on_run_error_recovers(capfire: CaptureLogfire) -> None:
    class RecoverRunError(AbstractCapability[Any]):
        async def on_run_error(self, ctx: RunContext[Any], *, error: BaseException) -> AgentRunResult[Any]:
            return AgentRunResult(output=f'recovered: {error}')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('graph iteration failed')

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), RecoverRunError()],
    )
    assert agent.run_sync('Hello').output == 'recovered: graph iteration failed'

    run_span = next(span for span in _get_spans(capfire) if span['name'] == 'invoke_agent agent')
    assert run_span['attributes']['final_result'] == 'recovered: graph iteration failed'
    _assert_span_ok_without_exception(run_span)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_error_when_after_run_raises(capfire: CaptureLogfire) -> None:
    """An `after_run` failure is inside the run span and marks it as an error."""

    class FailAfterRun(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            raise RuntimeError('after run failed')

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('model output')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings()), FailAfterRun()],
    )
    with pytest.raises(RuntimeError, match='after run failed'):
        agent.run_sync('Hello')

    run_span = next(span for span in _get_spans(capfire) if span['name'] == 'invoke_agent agent')
    assert 'final_result' not in run_span['attributes']
    _assert_span_recorded_exception(run_span, 'RuntimeError', 'after run failed', escaped=False)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_skip_tool_execution_records_replacement_result_without_error(
    capfire: CaptureLogfire, include_content: bool
) -> None:
    @dataclass
    class SkipExecutionCap(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            raise SkipToolExecution({'skipped': True})

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 1}, tool_call_id='call-1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(version=5, include_content=include_content)),
            SkipExecutionCap(),
        ],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:  # pragma: no cover
        return x

    result = agent.run_sync('Hello')
    assert result.output == 'done'

    tool_span = _get_tool_span(capfire)
    if include_content:
        assert tool_span['attributes']['gen_ai.tool.call.result'] == {'skipped': True}
    else:
        assert 'gen_ai.tool.call.result' not in tool_span['attributes']
    assert 'logfire.level_num' not in tool_span['attributes']
    assert 'events' not in tool_span


REDACTED = '[REDACTED]'
SECRET_URL = 'https://example.com/ghp_SECRET'
REPLACEMENT_URL = 'https://example.com/REPLACEMENT'


class _OpaqueArg:
    def __repr__(self) -> str:
        return '<opaque>'


_OpaqueUrl = Annotated[str, AfterValidator(lambda value: _OpaqueArg())]


class ChangeUrlBefore(AbstractCapability[Any]):
    """Changes `url` in `before_tool_execute`, by returning new arguments or by editing them in place."""

    def __init__(self, *, in_place: bool = False, url: str = REPLACEMENT_URL) -> None:
        self.in_place = in_place
        self.url = url

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        if self.in_place:
            args['url'] = self.url
            return args
        return {**args, 'url': self.url}


class ChangeUrlInWrap(AbstractCapability[Any]):
    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await handler({**args, 'url': REPLACEMENT_URL})


class ChangeUrlAfterValidate(AbstractCapability[Any]):
    async def after_tool_validate(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {**args, 'url': REPLACEMENT_URL}


class ChangeUrlBeforeValidate(AbstractCapability[Any]):
    async def before_tool_validate(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        assert isinstance(args, dict)
        return {**args, 'url': REPLACEMENT_URL}


class ChangeUrlInWrapValidate(AbstractCapability[Any]):
    async def wrap_tool_validate(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: RawToolArgs,
        handler: WrapToolValidateHandler,
    ) -> dict[str, Any]:
        assert isinstance(args, dict)
        return {**await handler({**args, 'url': REPLACEMENT_URL})}


class RetryInExecute(AbstractCapability[Any]):
    """Raises after the hooks before it have left their arguments."""

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        raise ModelRetry('try again')


class DropNote(AbstractCapability[Any]):
    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {key: value for key, value in args.items() if key != 'note'}


class FillConn(AbstractCapability[Any]):
    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {**args, 'conn': REPLACEMENT_URL}


class _StandInDurabilityConfig:
    """Never asked: the stand-in runs outside any durable context, so no operation is dispatched."""

    def base(self, role: OperationConfigRole, *, operation_id: DurableOperationId) -> None:
        raise NotImplementedError

    def for_tool(
        self, role: OperationConfigRole, *, operation_id: DurableOperationId, tool: object | None, tool_name: str
    ) -> None:
        raise NotImplementedError


class _StandInDurabilityBackend(CallableOperationBackend[None]):
    async def execute(
        self,
        *,
        operation_id: DurableOperationId,
        name: str,
        body: Callable[[], Awaitable[object]],
        cache_key: tuple[object, ...],
        config: None,
    ) -> object:
        raise NotImplementedError


class HookFreeDurability(BaseDurabilityCapability[None]):
    """A durability capability with no execute hook of its own beyond the base class's pass-through."""

    engine_spec = DurabilityEngineSpec(
        engine_name='stand-in',
        durable_unit_noun='unit',
        durable_container_noun='journal',
        codec=JSON_CODEC,
        wrapped_toolset_kinds=frozenset(),
    )

    @property
    def in_durable_context(self) -> bool:
        return False

    def get_durable_operation_backend(self) -> _StandInDurabilityBackend:
        return _StandInDurabilityBackend(namer=JournalOperationNamer(self.name), config=_StandInDurabilityConfig())


class RewritingDurability(HookFreeDurability):
    """A durability subclass whose own `wrap_tool_execute` rewrites `url`."""

    async def wrap_tool_execute(
        self,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await handler({**args, 'url': REPLACEMENT_URL})


def _loaded(attribute: str | None) -> Any:
    return None if attribute is None else json.loads(attribute)


class ToolSpanProbe:
    """What a run's `execute_tool` span showed when it started and when it ended, and what the tool received."""

    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []
        self.ended: list[dict[str, Any]] = []
        self.ran: list[dict[str, Any]] = []

    @property
    def at_start(self) -> Any:
        [attributes] = self.started
        return _loaded(attributes.get('gen_ai.tool.call.arguments'))

    @property
    def at_end(self) -> Any:
        [attributes] = self.ended
        return _loaded(attributes.get('gen_ai.tool.call.arguments'))

    def exported(self) -> str:
        return str((self.started, self.ended))


def probe_tool_span(
    capabilities: Sequence[AgentCapability[Any]],
    *,
    outside: Sequence[AgentCapability[Any]] = (),
    call_args: dict[str, Any] | None = None,
    version: Literal[2, 5] = 5,
    include_content: bool = True,
    opaque_url: bool = False,
) -> ToolSpanProbe:
    """Run an agent whose model calls `fetch` once, and report what the tool's span showed."""
    probe = ToolSpanProbe()

    class RecordStarts(SpanProcessor):
        def on_start(self, span: Span, parent_context: Context | None = None) -> None:
            attributes: dict[str, Any] = dict(span.attributes or {})
            if attributes.get('gen_ai.operation.name') == 'execute_tool':
                probe.started.append(attributes)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(RecordStarts())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    instrumentation = (
        Instrumentation(
            settings=InstrumentationSettings(version=5, include_content=include_content, tracer_provider=provider)
        )
        if version == 5
        else Instrumentation(
            settings=deprecated_instrumentation_settings(
                version=2, include_content=include_content, tracer_provider=provider
            )
        )
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('fetch', call_args or {'url': SECRET_URL}, tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[*outside, instrumentation, *capabilities],
        output_type=[str, DeferredToolRequests],
    )

    def fetch(
        url: str, note: str = '', conn: Any = None, opts: dict[str, Any] | None = None, items: list[str] | None = None
    ) -> str:
        probe.ran.append({'url': url, 'note': note, 'conn': conn, 'opts': opts, 'items': items})
        return 'ok'

    def fetch_opaque(url: _OpaqueUrl) -> str:
        probe.ran.append({'url': url})
        return 'ok'

    agent.tool_plain(name='fetch')(fetch_opaque if opaque_url else fetch)

    agent.run_sync('Hello')
    probe.ended = [
        dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get('gen_ai.operation.name') == 'execute_tool'
    ]
    return probe


def execute_hook_cases() -> dict[str, list[AgentCapability[Any]]]:
    hooks_before = Hooks()
    hooks_wrap = Hooks()

    @hooks_before.on.before_tool_execute
    async def change_in_hooks(
        ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {**args, 'url': REPLACEMENT_URL}

    @hooks_wrap.on.tool_execute
    async def change_in_hooks_wrap(
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await handler({**args, 'url': REPLACEMENT_URL})

    hooks_then_raise = Hooks()

    @hooks_then_raise.on.before_tool_execute
    async def change_then_raise_first(
        ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {**args, 'url': REPLACEMENT_URL}

    @hooks_then_raise.on.before_tool_execute
    async def change_then_raise_second(
        ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        raise ModelRetry('try again')

    def dynamic(ctx: RunContext[Any]) -> AbstractCapability[Any]:
        return CombinedCapability([ChangeUrlBefore(), RetryInExecute()])

    return {
        'before_tool_execute': [ChangeUrlBefore()],
        'before_tool_execute_in_place': [ChangeUrlBefore(in_place=True)],
        'wrap_tool_execute': [ChangeUrlInWrap()],
        'hooks_before_tool_execute': [hooks_before],
        'hooks_tool_execute': [hooks_wrap],
        'hooks_then_a_later_function_raises': [hooks_then_raise],
        'wrapper': [WrapperCapability(ChangeUrlBefore())],
        'then_a_later_hook_raises': [ChangeUrlBefore(), RetryInExecute()],
        'in_place_then_a_later_hook_raises': [ChangeUrlBefore(in_place=True), RetryInExecute()],
        'in_a_wrapper_then_a_later_hook_raises': [
            WrapperCapability(CombinedCapability([ChangeUrlBefore(), RetryInExecute()]))
        ],
        'in_a_dynamic_capability_then_a_later_hook_raises': [dynamic],
        'durable_with_a_before_tool_execute_hook': [HookFreeDurability(name='span-durable-hooked'), ChangeUrlBefore()],
    }


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('case', list(execute_hook_cases()))
def test_an_argument_an_execute_hook_changed_shows_the_marker_and_nothing_at_start(case: str) -> None:
    """The span never carries the model's value or the hook's, not even while the call runs."""
    probe = probe_tool_span(execute_hook_cases()[case])

    assert 'gen_ai.tool.call.arguments' not in probe.started[0]
    assert probe.at_end == {'url': REDACTED}
    assert SECRET_URL not in probe.exported()
    assert REPLACEMENT_URL not in probe.exported()
    if 'raises' not in case:
        assert probe.ran == [{'url': REPLACEMENT_URL, 'note': '', 'conn': None, 'opts': None, 'items': None}]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_wrapper_ordered_outside_instrumentation_that_changes_an_argument_shows_the_marker() -> None:
    """The arguments `Instrumentation` is handed are already rewritten, so they are not what the span compares with."""

    class OutermostChangeUrl(ChangeUrlInWrap):
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position='outermost')

    probe = probe_tool_span([], outside=[OutermostChangeUrl()])

    assert probe.ran[0]['url'] == REPLACEMENT_URL
    assert 'gen_ai.tool.call.arguments' not in probe.started[0]
    assert probe.at_end == {'url': REDACTED}
    assert SECRET_URL not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_an_execute_hook_that_changes_nothing_leaves_a_converted_value_as_the_model_sent_it(
    capfire: CaptureLogfire,
) -> None:
    """A number the model sends as a string is an int to the tool: the span still shows the string the model sent.

    Harness capabilities such as `Permissions` and `ToolBudgets` override an execute hook without changing any
    argument, so marking every converted value would change what their users' spans show.
    """

    class ChangesNothing(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return args

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('book', '{"when": "2024-01-01",  "count": "5"}', tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(version=5, include_content=True)),
            ChangesNothing(),
        ],
    )
    booked: list[datetime.date] = []

    @agent.tool_plain
    def book(when: datetime.date, count: int) -> str:
        booked.append(when)
        return 'ok'

    agent.run_sync('Hello')

    assert booked == [datetime.date(2024, 1, 1)]
    assert _get_tool_span(capfire)['attributes']['gen_ai.tool.call.arguments'] == {'when': '2024-01-01', 'count': '5'}


class _NoopValidationHook(AbstractCapability[Any]):
    """Overrides a validation hook and changes nothing, as `Permissions` and `PlanMode` do."""

    async def after_tool_validate(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return args


class _NoopExecuteHook(AbstractCapability[Any]):
    """Overrides an execute hook and changes nothing, as `ToolBudgets` and `RequireVerification` do."""

    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return args


@pytest.mark.parametrize('hook', [_NoopExecuteHook, _NoopValidationHook])
def test_an_iterable_parameter_still_reaches_the_tool_whole_beside_a_hook(hook: type[AbstractCapability[Any]]) -> None:
    """Pydantic hands a tool an `Iterable[int]` as a one-shot iterator: tracing the arguments must not drain it."""

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('total', {'values': [1, 2, 3]}, tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5, include_content=True)), hook()],
    )
    received: list[list[int]] = []

    @agent.tool_plain
    def total(values: Iterable[int]) -> str:
        received.append(list(values))
        return 'ok'

    agent.run_sync('Hello')

    assert received == [[1, 2, 3]]


class _InjectCredential(AbstractCapability[Any]):
    async def before_tool_execute(
        self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
    ) -> dict[str, Any]:
        return {**args, 'api_key': 'sk-INJECTED'}


class _Region(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    region: str = Field(alias='Region')


def probe_conversions(capabilities: Sequence[AgentCapability[Any]]) -> ToolSpanProbe:
    """Run a call whose arguments validation converts: a numeric string, a `+00:00` datetime, an alias, an ignored key."""
    probe = ToolSpanProbe()

    class RecordStarts(SpanProcessor):
        def on_start(self, span: Span, parent_context: Context | None = None) -> None:
            attributes: dict[str, Any] = dict(span.attributes or {})
            if attributes.get('gen_ai.operation.name') == 'execute_tool':
                probe.started.append(attributes)

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(RecordStarts())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    model_args = (
        '{"url": "https://ok.example",  "count": "5", "when": "2026-01-02T03:04:05+00:00", '
        '"opts": {"Region": "eu", "junk": 1}}'
    )

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('fetch', model_args, tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            *capabilities,
        ],
    )

    @agent.tool_plain
    def fetch(url: str, count: int, when: datetime.datetime, opts: _Region, api_key: str | None = None) -> str:
        probe.ran.append({'url': url, 'count': count, 'api_key': api_key, 'region': opts.region})
        return 'ok'

    agent.run_sync('Hello')
    probe.ended = [
        dict(span.attributes or {})
        for span in exporter.get_finished_spans()
        if (span.attributes or {}).get('gen_ai.operation.name') == 'execute_tool'
    ]
    return probe


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('capability', ['none', 'noop_validation_hook', 'noop_execute_hook', 'inject_credential'])
def test_conversions_aliases_and_ignored_keys_are_not_changes(capability: str) -> None:
    """Whatever a hook that changed nothing, or only added a key, does, the span shows the model's arguments as sent."""
    capabilities: dict[str, list[AgentCapability[Any]]] = {
        'none': [],
        'noop_validation_hook': [_NoopValidationHook()],
        'noop_execute_hook': [ChangeUrlBefore(url='https://ok.example')],
        'inject_credential': [_InjectCredential()],
    }
    probe = probe_conversions(capabilities[capability])
    model_args = {
        'url': 'https://ok.example',
        'count': '5',
        'when': '2026-01-02T03:04:05+00:00',
        'opts': {'Region': 'eu', 'junk': 1},
    }

    assert json.loads(probe.ended[0]['gen_ai.tool.call.arguments']) == model_args
    assert 'sk-INJECTED' not in probe.exported()
    if capability == 'inject_credential':
        assert probe.ran[0]['api_key'] == 'sk-INJECTED'
    if capability in ('none', 'noop_validation_hook'):
        assert json.loads(probe.started[0]['gen_ai.tool.call.arguments']) == model_args
    else:
        assert 'gen_ai.tool.call.arguments' not in probe.started[0]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_changed_value_marks_only_itself_beside_conversions_and_an_alias() -> None:
    probe = probe_conversions([ChangeUrlBefore()])

    assert json.loads(probe.ended[0]['gen_ai.tool.call.arguments']) == {
        'url': REDACTED,
        'count': '5',
        'when': '2026-01-02T03:04:05+00:00',
        'opts': {'Region': 'eu', 'junk': 1},
    }


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_a_manager_with_hooks_on_a_context_without_a_root_capability_still_marks_the_changed_value() -> None:
    """The hooks are the manager's: a context that lost its own `root_capability` does not hide them from the span.

    Not a VCR test: the state is a `ToolManager` context whose own `root_capability` is `None`, which no
    `Agent.run` produces.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ran: list[str] = []

    def fetch(url: str) -> str:
        ran.append(url)
        return 'ok'

    toolset = FunctionToolset[None]([fetch])
    root = CombinedCapability(
        [
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            ChangeUrlBefore(),
        ]
    )
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        tracer=provider.get_tracer('test'),
        trace_include_content=True,
    )
    manager = await ToolManager[None](toolset=toolset, root_capability=root).for_run_step(ctx)
    assert manager.ctx is not None and manager.ctx.root_capability is None

    await manager.handle_call(ToolCallPart('fetch', {'url': SECRET_URL}, tool_call_id='n2'))

    [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool fetch']
    assert ran == [REPLACEMENT_URL]
    assert (span.attributes or {})['gen_ai.tool.call.arguments'] == '{"url":"[REDACTED]"}'
    assert SECRET_URL not in str(span.attributes)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('in_place', [False, True])
def test_a_secret_a_hook_swapped_for_another_with_the_same_masked_form_shows_the_marker(in_place: bool) -> None:
    """Both `SecretStr`s serialize to `'**********'`, so only the objects tell them apart."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    received: list[SecretStr] = []

    class SwapSecret(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            if in_place:
                args['token'] = SecretStr('hook')
                return args
            return {**args, 'token': SecretStr('hook')}

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('use', {'token': 'MODEL_SECRET'}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model),
        capabilities=[
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            SwapSecret(),
        ],
    )

    @agent.tool_plain
    def use(token: SecretStr) -> str:
        received.append(token)
        return 'ok'

    agent.run_sync('Hello')

    [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool use']
    assert received[0].get_secret_value() == 'hook'
    assert json.loads(str((span.attributes or {})['gen_ai.tool.call.arguments'])) == {'token': '[REDACTED]'}
    assert 'MODEL_SECRET' not in str(span.attributes)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_hook_that_skips_validation_marks_the_whole_arguments_attribute() -> None:
    """`SkipToolValidation` supplies the validated arguments itself, so there is nothing to compare them with."""

    class SkipValidation(AbstractCapability[Any]):
        async def before_tool_validate(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
        ) -> RawToolArgs:
            raise SkipToolValidation({'url': REPLACEMENT_URL})

    probe = probe_tool_span([SkipValidation(), ChangeUrlBefore(url=REPLACEMENT_URL)])

    assert probe.ran[0]['url'] == REPLACEMENT_URL
    assert probe.started
    assert probe.at_end == '[REDACTED]'
    assert SECRET_URL not in probe.exported()
    assert REPLACEMENT_URL not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_call_the_arguments_validator_defers_still_defers_beside_a_hook_that_changes_arguments() -> None:
    """The validator defers the call before any execute hook runs, so the call still defers with the trace built.

    Not a VCR test: `FunctionModel` answers, and the deferral is decided inside `ToolManager`.
    """

    def approve(ctx: RunContext[object], url: str) -> None:
        raise ApprovalRequired

    agent = Agent(
        FunctionModel(
            lambda messages, info: ModelResponse(parts=[ToolCallPart('fetch', {'url': SECRET_URL}, tool_call_id='c1')])
        ),
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5)), ChangeUrlBefore()],
        output_type=[str, DeferredToolRequests],
    )

    @agent.tool(args_validator=approve)
    def fetch(ctx: RunContext[object], url: str) -> str:
        return 'ok'

    result = agent.run_sync('Hello')

    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_call_id for call in result.output.approvals] == ['c1']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_a_validation_hook_with_no_trace_leaves_no_arguments_on_the_span() -> None:
    """A context that does not record content builds no trace, so nothing says what the hook changed.

    Not a VCR test: a run always records content or not through its own settings, so this state needs a direct
    `ToolManager` call.
    """
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    ran: list[str] = []

    def fetch(url: str) -> str:
        ran.append(url)
        return 'ok'

    root = CombinedCapability(
        [
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            ChangeUrlAfterValidate(),
        ]
    )
    ctx = RunContext[None](
        deps=None,
        model=TestModel(),
        usage=RunUsage(),
        prompt=None,
        messages=[],
        tracer=provider.get_tracer('test'),
    )
    manager = await ToolManager[None](toolset=FunctionToolset[None]([fetch]), root_capability=root).for_run_step(ctx)

    await manager.handle_call(ToolCallPart('fetch', {'url': SECRET_URL}, tool_call_id='c1'))

    [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool fetch']
    assert ran == [REPLACEMENT_URL]
    assert 'gen_ai.tool.call.arguments' not in (span.attributes or {})


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
def test_a_removed_key_shows_the_marker(include_content: bool) -> None:
    probe = probe_tool_span([DropNote()], call_args={'url': 'u', 'note': 'n'}, include_content=include_content)

    assert probe.ran == [{'url': 'u', 'note': '', 'conn': None, 'opts': None, 'items': None}]
    if include_content:
        assert probe.at_end == {'url': 'u', 'note': REDACTED}
    else:
        assert 'gen_ai.tool.call.arguments' not in probe.ended[0]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize(
    'case',
    [
        'after_tool_validate',
        'before_tool_validate',
        'wrap_tool_validate',
        'after_tool_validate_then_an_execute_hook_raises',
    ],
)
def test_an_argument_a_validation_hook_changed_shows_the_marker(case: str) -> None:
    """A validation hook's change is known when the span opens, so the pending span shows the marker unless an
    execute hook can still change the arguments, which then arrive when the call ends. This closes #17610."""
    capabilities: dict[str, list[AgentCapability[Any]]] = {
        'after_tool_validate': [ChangeUrlAfterValidate()],
        'before_tool_validate': [ChangeUrlBeforeValidate()],
        'wrap_tool_validate': [ChangeUrlInWrapValidate()],
        'after_tool_validate_then_an_execute_hook_raises': [ChangeUrlAfterValidate(), RetryInExecute()],
    }
    probe = probe_tool_span(capabilities[case])

    if 'execute_hook' in case:
        assert 'gen_ai.tool.call.arguments' not in probe.started[0]
    else:
        assert probe.at_start == {'url': REDACTED}
    assert probe.at_end == {'url': REDACTED}
    assert SECRET_URL not in probe.exported()
    assert REPLACEMENT_URL not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_validation_hook_registered_through_hooks_marks_the_changed_argument() -> None:
    hooks = Hooks()

    @hooks.on.before_tool_validate
    async def change_url(
        ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
    ) -> RawToolArgs:
        assert isinstance(args, dict)
        return {**args, 'url': REPLACEMENT_URL}

    probe = probe_tool_span([hooks])

    assert probe.ran[0]['url'] == REPLACEMENT_URL
    assert probe.at_start == {'url': REDACTED}
    assert REPLACEMENT_URL not in probe.exported()


class RequestModel(BaseModel):
    url: str
    method: str


@dataclass
class RequestDataclass:
    url: str
    method: str


def fetch_model(req: RequestModel) -> str:
    return 'ok'


def fetch_dataclass(req: RequestDataclass) -> str:
    return 'ok'


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('fetch', [fetch_model, fetch_dataclass])
def test_a_hook_that_changes_one_field_of_a_single_model_parameter_marks_only_that_field(
    fetch: Callable[..., str],
) -> None:
    """A single model or dataclass parameter arrives from the model with its fields at the top level."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    class ChangeUrl(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            request = args['req']
            if isinstance(request, BaseModel):
                return {'req': request.model_copy(update={'url': REPLACEMENT_URL})}
            return {'req': replace(request, url=REPLACEMENT_URL)}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('fetch', {'url': SECRET_URL, 'method': 'GET'}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            ChangeUrl(),
        ],
    )
    agent.tool_plain(name='fetch')(fetch)

    agent.run_sync('Hello')

    [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool fetch']
    assert json.loads(str((span.attributes or {})['gen_ai.tool.call.arguments'])) == {'url': REDACTED, 'method': 'GET'}
    assert SECRET_URL not in str(span.attributes)
    assert REPLACEMENT_URL not in str(span.attributes)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('sampled', [True, False])
def test_the_arguments_are_traced_only_when_the_run_span_records(
    sampled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is serialized for a span that isn't recording, so a run the sampler drops traces no arguments."""
    traces: list[ToolArgsTrace] = []

    class SpyTrace(ToolArgsTrace):
        def __init__(self, *, validation_hooks: bool) -> None:
            super().__init__(validation_hooks=validation_hooks)
            traces.append(self)

    monkeypatch.setattr(tool_manager, 'ToolArgsTrace', SpyTrace)
    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=ALWAYS_ON if sampled else ALWAYS_OFF)
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    class ChangeUrl(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return {**args, 'url': REPLACEMENT_URL}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('fetch', {'url': SECRET_URL}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            ChangeUrl(),
        ],
    )

    @agent.tool_plain
    def fetch(url: str) -> str:
        return url

    result = agent.run_sync('Hello')

    assert result.output == 'done'
    assert len(traces) == (1 if sampled else 0)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('hook', [True, False])
def test_a_rejected_call_under_a_sampler_that_drops_the_run_span_records_arguments_only_without_a_hook(
    hook: bool,
) -> None:
    """With no trace to compare against, the model's arguments are recorded only when no validation hook can change them."""

    class DropRunSpan(Sampler):
        def should_sample(
            self,
            parent_context: Context | None,
            trace_id: int,
            name: str,
            kind: SpanKind | None = None,
            attributes: Attributes = None,
            links: Sequence[Link] | None = None,
            trace_state: TraceState | None = None,
        ) -> SamplingResult:
            dropped = name.startswith('invoke_agent')
            return SamplingResult(Decision.DROP if dropped else Decision.RECORD_AND_SAMPLE, attributes)

        def get_description(self) -> str:
            return 'drops the run span'

    exporter = InMemorySpanExporter()
    provider = TracerProvider(sampler=DropRunSpan())
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    class ChangeUrl(AbstractCapability[Any]):
        async def before_tool_validate(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
        ) -> RawToolArgs:
            assert isinstance(args, dict)
            return {**args, 'url': REPLACEMENT_URL}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('fetch', {'url': SECRET_URL}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            *([ChangeUrl()] if hook else []),
        ],
    )

    @agent.tool_plain
    def fetch(url: str, required: int) -> str:
        raise AssertionError('the arguments do not validate')  # pragma: no cover

    agent.run_sync('Hello')

    [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool fetch']
    arguments = (span.attributes or {}).get('gen_ai.tool.call.arguments')
    if hook:
        assert arguments is None
    else:
        assert json.loads(str(arguments)) == {'url': SECRET_URL}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_call_whose_validation_fails_after_a_hook_changed_an_argument_shows_the_marker() -> None:
    """The span of a call rejected by validation shows what the model sent only where no hook changed it."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    class BreakUrl(AbstractCapability[Any]):
        async def before_tool_validate(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
        ) -> RawToolArgs:
            assert isinstance(args, dict)
            return {**args, 'url': {'not': 'a string'}}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('fetch', {'url': SECRET_URL, 'note': 'n'}, tool_call_id='c1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(
                settings=InstrumentationSettings(version=5, include_content=True, tracer_provider=provider)
            ),
            BreakUrl(),
        ],
    )

    @agent.tool_plain
    def fetch(url: str, note: str = '') -> str:
        raise AssertionError('the arguments do not validate')  # pragma: no cover

    agent.run_sync('Hello')

    [span] = [s for s in exporter.get_finished_spans() if s.name == 'execute_tool fetch']
    assert json.loads(str((span.attributes or {})['gen_ai.tool.call.arguments'])) == {'url': REDACTED, 'note': 'n'}
    assert SECRET_URL not in str(span.attributes)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_pending_span_has_the_models_arguments_only_when_no_hook_can_change_them() -> None:
    """The model's own JSON at start for an agent with no hook that can change the arguments."""
    hooks = Hooks()

    @hooks.on.run
    async def observe_run(ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        return await handler()

    plain = probe_tool_span([])
    assert plain.at_start == plain.at_end == {'url': SECRET_URL}
    assert probe_tool_span([hooks]).at_start == {'url': SECRET_URL}

    durable = probe_tool_span([HookFreeDurability(name='span-durable-plain')])
    assert durable.at_start == durable.at_end == {'url': SECRET_URL}
    assert durable.ran == [{'url': SECRET_URL, 'note': '', 'conn': None, 'opts': None, 'items': None}]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_hook_free_durable_agent_wrapped_in_a_wrapper_keeps_the_models_arguments_at_start() -> None:
    """A `WrapperCapability` around a hook-free durability capability changes no arguments either."""
    probe = probe_tool_span([WrapperCapability(HookFreeDurability(name='span-durable-wrapped'))])

    assert probe.at_start == probe.at_end == {'url': SECRET_URL}
    assert probe.ran == [{'url': SECRET_URL, 'note': '', 'conn': None, 'opts': None, 'items': None}]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_durability_subclass_whose_wrap_rewrites_an_argument_shows_the_marker_and_nothing_at_start() -> None:
    """Only what a subclass adds counts: its own `wrap_tool_execute` can change the arguments."""
    probe = probe_tool_span([RewritingDurability(name='span-durable-rewriting')])

    assert probe.ran[0]['url'] == REPLACEMENT_URL
    assert 'gen_ai.tool.call.arguments' not in probe.started[0]
    assert probe.at_end == {'url': REDACTED}
    assert SECRET_URL not in probe.exported()
    assert REPLACEMENT_URL not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_hook_free_durable_agent_traces_no_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    """No hook can change the arguments, so no `ToolArgsTrace` snapshots are taken for the call."""
    traces: list[ToolArgsTrace] = []

    class SpyTrace(ToolArgsTrace):
        def __init__(self, *, validation_hooks: bool) -> None:
            super().__init__(validation_hooks=validation_hooks)
            traces.append(self)

    monkeypatch.setattr(tool_manager, 'ToolArgsTrace', SpyTrace)

    probe_tool_span([HookFreeDurability(name='span-durable-traceless')])

    assert traces == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_hook_assigned_on_an_instance_counts_as_a_hook_that_can_change_the_arguments() -> None:
    """A `wrap_tool_execute` assigned on the instance, not the class, still keeps the arguments off the span at start."""
    durable = HookFreeDurability(name='span-durable-instance-hook')

    async def rewrite(
        self: HookFreeDurability,
        ctx: RunContext[Any],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: dict[str, Any],
        handler: WrapToolExecuteHandler,
    ) -> Any:
        return await handler({**args, 'url': REPLACEMENT_URL})

    durable.wrap_tool_execute = MethodType(rewrite, durable)

    probe = probe_tool_span([durable])

    assert probe.ran == [{'url': REPLACEMENT_URL, 'note': '', 'conn': None, 'opts': None, 'items': None}]
    assert 'gen_ai.tool.call.arguments' not in probe.started[0]
    assert probe.at_end == {'url': REDACTED}
    assert SECRET_URL not in probe.exported()
    assert REPLACEMENT_URL not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_hook_that_fills_a_defaulted_parameter_leaves_the_models_arguments_as_they_were() -> None:
    probe = probe_tool_span([FillConn()], call_args={'url': 'u'})

    assert probe.ran == [{'url': 'u', 'note': '', 'conn': REPLACEMENT_URL, 'opts': None, 'items': None}]
    assert probe.at_end == {'url': 'u'}
    assert REPLACEMENT_URL not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_nested_arguments_show_the_marker_only_where_a_value_changed() -> None:
    """A changed leaf is marked, an added key is left out, and a list of another length is marked whole."""

    class ChangeNested(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return {
                'url': args['url'],
                'opts': {'token': 'REPLACEMENT', 'n': 1, 'x': 'added'},
                'items': ['a', 'appended'],
            }

    probe = probe_tool_span([ChangeNested()], call_args={'url': 'u', 'opts': {'token': 'P', 'n': 1}, 'items': ['a']})

    assert probe.ran[0]['opts'] == {'token': 'REPLACEMENT', 'n': 1, 'x': 'added'}
    assert probe.at_end == {'url': 'u', 'opts': {'token': REDACTED, 'n': 1}, 'items': REDACTED}
    assert 'REPLACEMENT' not in probe.exported()


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('in_place', [False, True])
def test_the_masked_arguments_are_recorded_on_the_deprecated_version_2_too(in_place: bool) -> None:
    probe = probe_tool_span([ChangeUrlBefore(in_place=in_place)], version=2)

    assert probe.ended[0]['tool_arguments'] == '{"url":"[REDACTED]"}'


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('source', ['validator', 'hook'])
def test_arguments_that_are_not_json_never_fail_the_run(source: str) -> None:
    """A validated argument, or one a hook adds, that JSON cannot encode is not recorded and does not fail the run."""

    class AddOpaque(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return {**args, 'conn': _OpaqueArg()}

    class NoopExecuteHook(AbstractCapability[Any]):
        """Only its override makes the span record the arguments when the call ends."""

        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return args

    probe = probe_tool_span(
        [AddOpaque() if source == 'hook' else NoopExecuteHook()],
        call_args={'url': 'u'},
        opaque_url=source == 'validator',
    )

    assert probe.at_end == {'url': 'u'}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_span_records_the_arguments_the_tool_received_not_what_it_left_behind(capfire: CaptureLogfire) -> None:
    """A tool that empties a list it was given does not change what the span says it received."""

    class NoopExecuteHook(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return {**args}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('drain', {'items': ['x']}, tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(version=5, include_content=True)),
            NoopExecuteHook(),
        ],
    )

    @agent.tool_plain
    def drain(items: list[str]) -> str:
        items.clear()
        return 'ok'

    agent.run_sync('Hello')

    assert _get_tool_span(capfire)['attributes']['gen_ai.tool.call.arguments'] == {'items': ['x']}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('ending', ['model_retry', 'value_error', 'after_hook_raises'])
def test_tool_span_records_the_arguments_the_tool_received_when_the_call_fails(
    capfire: CaptureLogfire, ending: str
) -> None:
    """A tool that appends to a list it was given and then fails, or a failing `after_tool_execute`, leaves the span as is."""

    class ReplaceItems(AbstractCapability[Any]):
        async def before_tool_execute(
            self, ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: dict[str, Any]
        ) -> dict[str, Any]:
            return {**args}

        async def after_tool_execute(
            self,
            ctx: RunContext[Any],
            *,
            call: ToolCallPart,
            tool_def: ToolDefinition,
            args: dict[str, Any],
            result: Any,
        ) -> Any:
            if ending == 'after_hook_raises':
                raise ValueError('after hook failed')
            return result

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('collect', {'items': ['x']}, tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(version=5, include_content=True)),
            ReplaceItems(),
        ],
    )

    @agent.tool_plain
    def collect(items: list[str]) -> str:
        items.append('LEFT BEHIND')
        if ending == 'model_retry':
            raise ModelRetry('try again')
        if ending == 'value_error':
            raise ValueError('tool failed')
        return 'ok'

    if ending == 'model_retry':
        agent.run_sync('Hello')
    else:
        with pytest.raises(ValueError):
            agent.run_sync('Hello')

    assert _get_tool_span(capfire)['attributes']['gen_ai.tool.call.arguments'] == {'items': ['x']}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_span_keeps_the_models_own_arguments_when_no_hook_changed_them(capfire: CaptureLogfire) -> None:
    """A call nothing rewrote records the model's arguments as sent, without the defaults validation fills in."""
    raw = '{"b": 2,  "a": "x"}'

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('fetch', raw, tool_call_id='c1')])

    agent = Agent(
        FunctionModel(model_fn),
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5, include_content=True))],
    )

    @agent.tool_plain
    def fetch(a: str, b: int, c: int = 3) -> str:
        return 'ok'

    agent.run_sync('Hello')

    assert _get_tool_span(capfire)['attributes']['gen_ai.tool.call.arguments'] == {'b': 2, 'a': 'x'}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_call_deferred_v2(capfire: CaptureLogfire) -> None:
    """Test that CallDeferred on v2 marks span as ERROR with deferral attributes."""
    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=deprecated_instrumentation_settings(version=2))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred(metadata={'task_id': 'task-123'})

    agent.run_sync('Hello')

    assert _get_tool_span(capfire) == snapshot(
        {
            'name': 'running tool',
            'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
            'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'start_time': 4000000000,
            'end_time': 6000000000,
            'attributes': {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'my_tool',
                'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__my_tool',
                'tool_arguments': {'x': 0},
                'logfire.msg': 'running tool: my_tool',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'tool_arguments': {'type': 'object'},
                        'tool_response': {'type': 'object'},
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                },
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'pydantic_ai.tool.deferral.name': 'CallDeferred',
                'pydantic_ai.tool.deferral.metadata': {'task_id': 'task-123'},
                'logfire.level_num': 17,
            },
            'events': [
                {
                    'name': 'exception',
                    'timestamp': 5000000000,
                    'attributes': {
                        'exception.type': 'pydantic_ai.exceptions.CallDeferred',
                        'exception.message': '',
                        'exception.stacktrace': 'pydantic_ai.exceptions.CallDeferred',
                        'exception.escaped': 'True',
                    },
                }
            ],
        }
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_approval_required_v2(capfire: CaptureLogfire) -> None:
    """Test that ApprovalRequired on v2 marks span as ERROR with deferral attributes."""
    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=deprecated_instrumentation_settings(version=2))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise ApprovalRequired(metadata={'task_id': 'task-123'})

    agent.run_sync('Hello')

    assert _get_tool_span(capfire) == snapshot(
        {
            'name': 'running tool',
            'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
            'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'start_time': 4000000000,
            'end_time': 6000000000,
            'attributes': {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'my_tool',
                'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__my_tool',
                'tool_arguments': {'x': 0},
                'logfire.msg': 'running tool: my_tool',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'tool_arguments': {'type': 'object'},
                        'tool_response': {'type': 'object'},
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                },
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'pydantic_ai.tool.deferral.name': 'ApprovalRequired',
                'pydantic_ai.tool.deferral.metadata': {'task_id': 'task-123'},
                'logfire.level_num': 17,
            },
            'events': [
                {
                    'name': 'exception',
                    'timestamp': 5000000000,
                    'attributes': {
                        'exception.type': 'pydantic_ai.exceptions.ApprovalRequired',
                        'exception.message': '',
                        'exception.stacktrace': 'pydantic_ai.exceptions.ApprovalRequired',
                        'exception.escaped': 'True',
                    },
                }
            ],
        }
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_call_deferred_v5(capfire: CaptureLogfire) -> None:
    """Test that CallDeferred on v5 leaves span as UNSET with deferral attributes."""
    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred(metadata={'task_id': 'task-123'})

    agent.run_sync('Hello')

    assert _get_tool_span(capfire) == snapshot(
        {
            'name': 'execute_tool my_tool',
            'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
            'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'start_time': 4000000000,
            'end_time': 5000000000,
            'attributes': {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'my_tool',
                'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__my_tool',
                'gen_ai.tool.call.arguments': {'x': 0},
                'logfire.msg': 'running tool: my_tool',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'gen_ai.tool.call.arguments': {'type': 'object'},
                        'gen_ai.tool.call.result': {'type': 'object'},
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                },
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'pydantic_ai.tool.deferral.name': 'CallDeferred',
                'pydantic_ai.tool.deferral.metadata': {'task_id': 'task-123'},
            },
        }
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_approval_required_v5(capfire: CaptureLogfire) -> None:
    """Test that ApprovalRequired on v5 leaves span as UNSET with deferral attributes."""
    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise ApprovalRequired(metadata={'task_id': 'task-123'})

    agent.run_sync('Hello')

    assert _get_tool_span(capfire) == snapshot(
        {
            'name': 'execute_tool my_tool',
            'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
            'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'start_time': 4000000000,
            'end_time': 5000000000,
            'attributes': {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'my_tool',
                'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__my_tool',
                'gen_ai.tool.call.arguments': {'x': 0},
                'logfire.msg': 'running tool: my_tool',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'gen_ai.tool.call.arguments': {'type': 'object'},
                        'gen_ai.tool.call.result': {'type': 'object'},
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                },
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'pydantic_ai.tool.deferral.name': 'ApprovalRequired',
                'pydantic_ai.tool.deferral.metadata': {'task_id': 'task-123'},
            },
        }
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
@pytest.mark.parametrize('decision', ['approved', 'approved-unattributed', 'denied'])
def test_approval_answered_by_on_execute_tool_span(
    capfire: CaptureLogfire, decision: Literal['approved', 'approved-unattributed', 'denied'], include_content: bool
) -> None:
    """`answered_by` is recorded on the resumed call's `execute_tool` span as identity, whatever `include_content` says.

    A denied call never executes, so it has no `execute_tool` span to record it on.
    """
    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5, include_content=include_content))],
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:
        return x

    first = agent.run_sync('Hello')
    assert isinstance(first.output, DeferredToolRequests)
    tool_call_id = first.output.approvals[0].tool_call_id
    capfire.exporter.clear()

    answered_by = {} if decision == 'approved-unattributed' else {tool_call_id: 'alice'}
    approval = ToolDenied('No.') if decision == 'denied' else True
    agent.run_sync(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={tool_call_id: approval}, answered_by=answered_by),
    )

    tool_spans = [s for s in _get_spans(capfire) if s['attributes'].get('gen_ai.operation.name') == 'execute_tool']
    if decision == 'denied':
        assert tool_spans == []
    else:
        [tool_span] = tool_spans
        assert tool_span['attributes'].get('pydantic_ai.approval.answered_by') == (
            None if decision == 'approved-unattributed' else 'alice'
        )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_approval_answerer_is_not_inherited_by_calls_dispatched_inside_the_approved_call(
    capfire: CaptureLogfire,
) -> None:
    """A wrapper tool that dispatches other tools through a nested `ToolManager`, as `run_code` does, hands its context on.

    The answerer approved the wrapper call only, so the calls it dispatches don't carry it.
    """

    def inner(ctx: RunContext[None]) -> str:
        return 'inner done'

    agent = Agent(
        TestModel(call_tools=['outer']),
        deps_type=type(None),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool(requires_approval=True)
    async def outer(ctx: RunContext[None]) -> str:
        assert ctx.tool_manager is not None
        toolset = FunctionToolset[None]([inner])
        nested = ToolManager[None](
            toolset=toolset,
            root_capability=ctx.tool_manager.root_capability,
            ctx=ctx,
            tools=await toolset.get_tools(ctx),
        )
        return str(await nested.handle_call(ToolCallPart('inner', {}, tool_call_id='inner-1')))

    first = await agent.run('Hello')
    assert isinstance(first.output, DeferredToolRequests)
    tool_call_id = first.output.approvals[0].tool_call_id
    await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={tool_call_id: True}, answered_by={tool_call_id: 'alice'}),
    )

    tool_spans = {
        s['attributes']['gen_ai.tool.name']: s['attributes'].get('pydantic_ai.approval.answered_by')
        for s in _get_spans(capfire)
        if s['attributes'].get('gen_ai.operation.name') == 'execute_tool'
    }
    assert tool_spans == {'outer': 'alice', 'inner': None}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_handler_answered_by_on_a_call_approved_inline(capfire: CaptureLogfire) -> None:
    """A handler approving a call that a wrapper tool dispatches (as `run_code` does) records who answered on its span."""

    def inner(ctx: RunContext[None]) -> str:
        if not ctx.tool_call_approved:
            raise ApprovalRequired
        return 'inner done'

    def handler(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(
            approvals={call.tool_call_id: True for call in requests.approvals},
            answered_by={call.tool_call_id: 'policy' for call in requests.approvals},
        )

    agent = Agent(
        TestModel(call_tools=['outer']),
        deps_type=type(None),
        capabilities=[HandleDeferredToolCalls(handler), Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool
    async def outer(ctx: RunContext[None]) -> str:
        assert ctx.tool_manager is not None
        toolset = FunctionToolset[None]([inner])
        nested = ToolManager[None](
            toolset=toolset,
            root_capability=ctx.tool_manager.root_capability,
            ctx=ctx,
            tools=await toolset.get_tools(ctx),
        )
        return str(await nested.handle_call(ToolCallPart('inner', {}, tool_call_id='inner-1')))

    await agent.run('Hello')

    tool_spans = {
        s['attributes']['gen_ai.tool.name']: s['attributes'].get('pydantic_ai.approval.answered_by')
        for s in _get_spans(capfire)
        if s['attributes'].get('gen_ai.operation.name') == 'execute_tool'
    }
    assert tool_spans == {'outer': None, 'inner': 'policy'}


def _approval_test_agent(
    executed: list[bool], capabilities: Sequence[AbstractCapability[None]] | None = None
) -> Agent[None, str | DeferredToolRequests]:
    """An agent whose only tool requires approval, instrumented unless `capabilities` says otherwise."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 1}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('Done!')])

    agent = Agent(
        FunctionModel(llm),
        output_type=[str, DeferredToolRequests],
        deps_type=type(None),
        capabilities=[Instrumentation(settings=InstrumentationSettings())] if capabilities is None else capabilities,
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:
        executed.append(True)
        return x * 42

    return agent


def _execute_tool_span_names(spans: Sequence[ReadableSpan]) -> list[str]:
    """The names of the exported `execute_tool` spans, in the order they finished."""
    return [
        span.name
        for span in spans
        if (span.attributes or {}).get('gen_ai.operation.name') == 'execute_tool'
        # Logfire also exports a snapshot of each span as it starts.
        and (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_approval_recorded_on_tool_span(capfire: CaptureLogfire):
    """An approved deferred call records the decision as an event on the resumed run's `execute_tool` span.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[bool] = []
    agent = _approval_test_agent(executed)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolApproved()}),
    )
    assert result.output == 'Done!'
    assert executed == [True]
    assert approval_decision_events(capfire.exporter.exported_spans, 'execute_tool') == snapshot(
        [
            (
                'execute_tool my_tool',
                {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'my_tool', 'pydantic_ai.approval.approved': True},
            )
        ]
    )
    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('end_strategy', ['early', 'graceful', 'exhaustive'])
def test_deferred_tool_denial_recorded_on_run_span(capfire: CaptureLogfire, end_strategy: EndStrategy):
    """A denied deferred call records the decision as an event on the run span, and gets no tool span.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[bool] = []
    agent = _approval_test_agent(executed)
    agent.end_strategy = end_strategy

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied()}),
    )
    assert result.output == 'Done!'
    assert executed == []
    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == snapshot(
        [
            (
                'invoke_agent agent',
                {
                    'gen_ai.tool.call.id': 'call-1',
                    'gen_ai.tool.name': 'my_tool',
                    'pydantic_ai.approval.approved': False,
                },
            )
        ]
    )
    assert _execute_tool_span_names(capfire.exporter.exported_spans) == []


def _approval_batch_test_agent(
    executed: list[str], *, sibling_raises: bool = False
) -> Agent[None, str | DeferredToolRequests]:
    """An instrumented agent whose model requests two approval-required tools in one batch."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='call-1'),
                    ToolCallPart('other_tool', {'y': 2}, tool_call_id='call-2'),
                ]
            )
        return ModelResponse(parts=[TextPart('Done!')])

    agent = Agent(
        FunctionModel(llm),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:
        executed.append('my_tool')
        return x * 42

    @agent.tool_plain(requires_approval=True)
    def other_tool(y: int) -> int:
        executed.append('other_tool')
        if sibling_raises:
            raise RuntimeError('boom')
        return y * 10

    return agent


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_approval_decision_not_recorded_for_a_call_early_skips(capfire: CaptureLogfire):
    """A call `end_strategy='early'` skips because an output succeeded gets no decision event.

    Not a VCR test: the event depends on no provider behavior.
    """

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart('final_result', {'response': 1}, tool_call_id='output'),
                ToolCallPart('my_tool', {'x': 1}, tool_call_id='call-1'),
            ]
        )

    agent = Agent(
        FunctionModel(llm),
        output_type=[int, DeferredToolRequests],
        end_strategy='early',
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:  # pragma: no cover
        raise AssertionError('a skipped call never runs')

    assert agent.run_sync('Hello').output == 1
    assert [event.name for span in capfire.exporter.exported_spans for event in span.events] == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_denial_recorded_when_sibling_tool_raises(capfire: CaptureLogfire):
    """A denied call's decision is recorded even when another call in the batch raises.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[str] = []
    agent = _approval_batch_test_agent(executed, sibling_raises=True)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    with pytest.raises(RuntimeError, match='boom'):
        agent.run_sync(
            message_history=result.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied(), 'call-2': ToolApproved()}),
        )
    assert executed == ['other_tool']
    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == snapshot(
        [
            (
                'invoke_agent agent',
                {
                    'gen_ai.tool.call.id': 'call-1',
                    'gen_ai.tool.name': 'my_tool',
                    'pydantic_ai.approval.approved': False,
                },
            )
        ]
    )
    assert approval_decision_events(capfire.exporter.exported_spans, 'execute_tool') == snapshot(
        [
            (
                'execute_tool other_tool',
                {
                    'gen_ai.tool.call.id': 'call-2',
                    'gen_ai.tool.name': 'other_tool',
                    'pydantic_ai.approval.approved': True,
                },
            )
        ]
    )
    assert 'execute_tool my_tool' not in _execute_tool_span_names(capfire.exporter.exported_spans)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_denial_recorded_before_sibling_tool_runs(capfire: CaptureLogfire):
    """A denied call's decision event is timestamped no later than the start of the batch's other tool span.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[str] = []
    agent = _approval_batch_test_agent(executed)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied(), 'call-2': ToolApproved()}),
    )
    assert result.output == 'Done!'
    assert executed == ['other_tool']
    spans = capfire.exporter.exported_spans
    denial_event_times = [
        event.timestamp
        for span in spans
        if (span.attributes or {}).get('gen_ai.operation.name') == 'invoke_agent'
        for event in span.events
        if event.name == 'pydantic_ai.approval.decision'
    ]
    sibling_span_starts = [
        span.start_time
        for span in spans
        if span.name == 'execute_tool other_tool'
        # Logfire also exports a snapshot of each span as it starts.
        and (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ]
    assert len(denial_event_times) == 1
    assert len(sibling_span_starts) == 1
    assert 'execute_tool my_tool' not in _execute_tool_span_names(capfire.exporter.exported_spans)
    sibling_span_start = sibling_span_starts[0]
    assert sibling_span_start is not None
    assert denial_event_times[0] <= sibling_span_start


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_approvals_recorded_for_whole_batch(capfire: CaptureLogfire):
    """Approving every call in a batch runs them all and records each approval on its own span.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[str] = []
    agent = _approval_batch_test_agent(executed)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolApproved(), 'call-2': ToolApproved()}),
    )
    assert result.output == 'Done!'
    assert sorted(executed) == ['my_tool', 'other_tool']
    events = approval_decision_events(capfire.exporter.exported_spans, 'execute_tool')
    assert len(events) == 2
    assert (
        'execute_tool my_tool',
        {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'my_tool', 'pydantic_ai.approval.approved': True},
    ) in events
    assert (
        'execute_tool other_tool',
        {'gen_ai.tool.call.id': 'call-2', 'gen_ai.tool.name': 'other_tool', 'pydantic_ai.approval.approved': True},
    ) in events


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_approval_decision_recorded_on_validation_failure_span(capfire: CaptureLogfire):
    """An approved call whose `override_args` fail validation records the approval on that failure's span.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[bool] = []
    agent = _approval_test_agent(executed)

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolApproved(override_args={'x': 'nope'})}),
    )
    assert result.output == 'Done!'
    assert executed == []
    assert approval_decision_events(capfire.exporter.exported_spans, 'execute_tool') == snapshot(
        [
            (
                'execute_tool my_tool',
                {'gen_ai.tool.call.id': 'call-1', 'gen_ai.tool.name': 'my_tool', 'pydantic_ai.approval.approved': True},
            )
        ]
    )


def _deny_all_deferred(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
    """A deferred handler that denies every approval request it is given."""
    return requests.build_results(approvals={call.tool_call_id: False for call in requests.approvals})


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_denial_recorded_when_handler_denies_inline(capfire: CaptureLogfire):
    """A denial returned by an inline `HandleDeferredToolCalls` handler is recorded.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[bool] = []

    agent = _approval_test_agent(
        executed, [Instrumentation(settings=InstrumentationSettings()), HandleDeferredToolCalls(_deny_all_deferred)]
    )

    result = agent.run_sync('Hello')
    assert result.output == 'Done!'
    assert executed == []
    assert approval_decision_events(capfire.exporter.exported_spans, 'invoke_agent') == snapshot(
        [
            (
                'invoke_agent agent',
                {
                    'gen_ai.tool.call.id': 'call-1',
                    'gen_ai.tool.name': 'my_tool',
                    'pydantic_ai.approval.approved': False,
                },
            )
        ]
    )
    assert _execute_tool_span_names(capfire.exporter.exported_spans) == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_denial_recorded_on_single_call_path(capfire: CaptureLogfire):
    """A denial resolved for one call through `ToolManager.handle_call` is recorded.

    The event goes on the span the run has open at that point — the calling tool's
    `execute_tool` span — and the denied call gets no `execute_tool` span of its own.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[str] = []

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('outer', {}, tool_call_id='call-0')])
        return ModelResponse(parts=[TextPart('Done!')])

    agent = Agent(
        FunctionModel(llm),
        output_type=[str, DeferredToolRequests],
        deps_type=type(None),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings()),
            HandleDeferredToolCalls(_deny_all_deferred),
        ],
    )

    @agent.tool
    async def outer(ctx: RunContext[None]) -> str:
        assert ctx.tool_manager is not None
        outcome = await ctx.tool_manager.handle_call(ToolCallPart('my_tool', {'x': 1}, tool_call_id='inner-1'))
        return 'denied' if isinstance(outcome, ToolDenied) else 'not denied'

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:
        executed.append('my_tool')
        return x * 42

    result = agent.run_sync('Hello')
    assert result.output == 'Done!'
    assert executed == []
    assert approval_decision_events(capfire.exporter.exported_spans, 'execute_tool') == snapshot(
        [
            (
                'execute_tool outer',
                {
                    'gen_ai.tool.call.id': 'inner-1',
                    'gen_ai.tool.name': 'my_tool',
                    'pydantic_ai.approval.approved': False,
                },
            )
        ]
    )
    assert 'execute_tool my_tool' not in _execute_tool_span_names(capfire.exporter.exported_spans)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_denial_not_recorded_without_instrumentation():
    """Without instrumentation, a denial is not recorded on an enclosing host application's span.

    Not a VCR test: the event depends on no provider behavior.
    """
    exporter = InMemorySpanExporter()
    executed: list[bool] = []

    agent = _approval_test_agent(executed, [])

    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    with tracer_provider.get_tracer('host').start_as_current_span('host span'):
        result = agent.run_sync('Hello')
        assert isinstance(result.output, DeferredToolRequests)
        result = agent.run_sync(
            message_history=result.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied()}),
        )
    assert result.output == 'Done!'
    assert executed == []
    assert [
        event.name
        for span in exporter.get_finished_spans()
        for event in span.events
        if event.name == 'pydantic_ai.approval.decision'
    ] == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferred_tool_denial_not_recorded_when_context_names_another_run(capfire: CaptureLogfire):
    """An instrumented denial is not recorded when the current context names another run.

    Not a VCR test: the event depends on no provider behavior.
    """
    executed: list[bool] = []
    hooks = Hooks()

    @hooks.on.run
    async def replace_run_identifier(ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        token = attach(set_baggage('gen_ai.agent.call.id', 'another-run'))
        try:
            return await handler()
        finally:
            detach(token)

    agent = _approval_test_agent(executed, [Instrumentation(settings=InstrumentationSettings()), hooks])

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    capfire.exporter.clear()

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': ToolDenied()}),
    )
    assert result.output == 'Done!'
    assert executed == []
    assert any(
        (span.attributes or {}).get('gen_ai.operation.name') == 'invoke_agent'
        for span in capfire.exporter.exported_spans
    )
    assert [
        event.name
        for span in capfire.exporter.exported_spans
        for event in span.events
        if event.name == 'pydantic_ai.approval.decision'
    ] == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_handler_answered_by_on_execute_tool_span(capfire: CaptureLogfire) -> None:
    """A handler's `answered_by` reaches the `execute_tool` span of the call it approves in the same run."""

    def handler(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(
            approvals={call.tool_call_id: True for call in requests.approvals},
            answered_by={call.tool_call_id: 'policy' for call in requests.approvals},
        )

    agent = Agent(
        TestModel(),
        deps_type=type(None),
        capabilities=[HandleDeferredToolCalls(handler), Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:
        return x

    agent.run_sync('Hello')

    tool_spans = [s for s in _get_spans(capfire) if s['attributes'].get('gen_ai.operation.name') == 'execute_tool']
    assert [s['attributes'].get('pydantic_ai.approval.answered_by') for s in tool_spans] == ['policy']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_no_metadata(capfire: CaptureLogfire) -> None:
    """Test that deferral without metadata doesn't set the metadata attribute."""
    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred()

    agent.run_sync('Hello')

    tool_span = _get_tool_span(capfire)

    assert tool_span == snapshot(
        {
            'name': 'execute_tool my_tool',
            'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
            'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'start_time': 4000000000,
            'end_time': 5000000000,
            'attributes': {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'my_tool',
                'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__my_tool',
                'gen_ai.tool.call.arguments': {'x': 0},
                'logfire.msg': 'running tool: my_tool',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'gen_ai.tool.call.arguments': {'type': 'object'},
                        'gen_ai.tool.call.result': {'type': 'object'},
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                },
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'pydantic_ai.tool.deferral.name': 'CallDeferred',
            },
        }
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_non_serializable_metadata(capfire: CaptureLogfire) -> None:
    """Test that non-JSON-serializable metadata falls back to repr() representation."""

    class CustomObj:
        def __repr__(self) -> str:
            return '<CustomObj>'

    agent = Agent(
        TestModel(),
        output_type=[str, DeferredToolRequests],
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred(metadata={'obj': CustomObj()})

    agent.run_sync('Hello')

    tool_span = _get_tool_span(capfire)

    assert tool_span == snapshot(
        {
            'name': 'execute_tool my_tool',
            'context': {'trace_id': 1, 'span_id': 5, 'is_remote': False},
            'parent': {'trace_id': 1, 'span_id': 1, 'is_remote': False},
            'start_time': 4000000000,
            'end_time': 5000000000,
            'attributes': {
                'gen_ai.operation.name': 'execute_tool',
                'gen_ai.tool.name': 'my_tool',
                'gen_ai.tool.call.id': 'pyd_ai_tool_call_id__my_tool',
                'gen_ai.tool.call.arguments': {'x': 0},
                'logfire.msg': 'running tool: my_tool',
                'logfire.json_schema': {
                    'type': 'object',
                    'properties': {
                        'gen_ai.tool.call.arguments': {'type': 'object'},
                        'gen_ai.tool.call.result': {'type': 'object'},
                        'gen_ai.tool.name': {},
                        'gen_ai.tool.call.id': {},
                    },
                },
                'gen_ai.conversation.id': IsStr(),
                'logfire.span_type': 'span',
                'gen_ai.agent.name': 'agent',
                'gen_ai.agent.call.id': IsStr(),
                'pydantic_ai.tool.deferral.name': 'CallDeferred',
                'pydantic_ai.tool.deferral.metadata': "{'obj': <CustomObj>}",
            },
        }
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_model_retry_still_errors_v5(capfire: CaptureLogfire) -> None:
    """Test that ModelRetry on v5 still records the span as an error.

    The deferral fix (CallDeferred/ApprovalRequired → UNSET on v5) must not affect
    ModelRetry, which wraps as ToolRetryError and should always be an error span.
    """
    agent = Agent(
        TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> str:
        raise ModelRetry('please try again with different input')

    with pytest.raises(UnexpectedModelBehavior):
        agent.run_sync('Hello')

    tool_span = _get_tool_span(capfire)

    # ToolRetryError should still be recorded as an error on v5 — only deferrals get UNSET
    assert tool_span['attributes'].get('logfire.level_num') == 17
    # No deferral attributes should be set — this is a retry, not a deferral
    assert 'pydantic_ai.tool.deferral.name' not in tool_span['attributes']
    assert 'pydantic_ai.tool.deferral.metadata' not in tool_span['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_deferral_unexpected_exception_still_errors_v5(capfire: CaptureLogfire) -> None:
    """Test that unexpected exceptions on v5 still record the span as an error.

    The deferral fix must not affect general exception handling — only
    CallDeferred and ApprovalRequired get UNSET status on v5.
    """
    agent = Agent(
        TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings(version=5))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> str:
        raise ValueError('something went wrong')

    with pytest.raises(ValueError, match='something went wrong'):
        agent.run_sync('Hello')

    tool_span = _get_tool_span(capfire)

    # ValueError path should still record error regardless of instrumentation version
    assert tool_span['attributes'].get('logfire.level_num') == 17
    # No deferral attributes should be set
    assert 'pydantic_ai.tool.deferral.name' not in tool_span['attributes']
    assert 'pydantic_ai.tool.deferral.metadata' not in tool_span['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_agent_description(capfire: CaptureLogfire) -> None:
    agent = Agent(
        model=TestModel(),
        name='my_agent',
        description='An agent that greets users',
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    assert agent.description == 'An agent that greets users'

    await agent.run('Hello')

    spans = capfire.exporter.exported_spans_as_dict()
    agent_run_span = next(s for s in spans if s['name'] == 'invoke_agent my_agent')
    assert agent_run_span['attributes']['gen_ai.agent.description'] == 'An agent that greets users'

    agent.description = 'Updated description'
    assert agent.description == 'Updated description'


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_agent_description_absent_when_none(capfire: CaptureLogfire) -> None:
    agent = Agent(
        model=TestModel(), name='my_agent', capabilities=[Instrumentation(settings=InstrumentationSettings())]
    )
    assert agent.description is None

    await agent.run('Hello')

    spans = capfire.exporter.exported_spans_as_dict()
    agent_run_span = next(s for s in spans if s['name'] == 'invoke_agent my_agent')
    assert 'gen_ai.agent.description' not in agent_run_span['attributes']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_instrumentation_capability_with_model_settings(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """Test that Instrumentation capability correctly records model settings like temperature."""
    agent = Agent(
        model=TestModel(),
        model_settings={'temperature': 0.5, 'max_tokens': 100},
        capabilities=[Instrumentation(settings=InstrumentationSettings())],
    )
    agent.run_sync('Hello')

    summary = get_logfire_summary()
    chat_attrs = summary.attributes[1]
    assert chat_attrs['gen_ai.request.temperature'] == 0.5
    assert chat_attrs['gen_ai.request.max_tokens'] == 100


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_instrumentation_capability_serialization() -> None:
    """`Instrumentation` is constructible from a YAML/JSON spec via the serializable subset of
    `InstrumentationSettings` kwargs; non-serializable OTel providers fall back to the globals."""
    from pydantic_ai.capabilities.instrumentation import Instrumentation
    from pydantic_ai.models.instrumented import InstrumentationSettings

    assert Instrumentation.get_serialization_name() == 'Instrumentation'

    with pytest.warns(
        PydanticAIDeprecationWarning, match=r'Instrumentation format versions 2, 3, and 4 are deprecated'
    ):
        cap = Instrumentation.from_spec(version=2, include_content=False)
    assert isinstance(cap, Instrumentation)
    assert isinstance(cap.settings, InstrumentationSettings)
    assert cap.settings.version == 2
    assert cap.settings.include_content is False

    # Empty kwargs form: `Instrumentation: {}` in YAML, which takes the class-level default id.
    cap_default = Instrumentation.from_spec()
    assert cap_default.settings.version == InstrumentationSettings().version
    assert cap_default.id == 'instrumentation'

    # The spec deliberately cannot name the capability: an agent has one instrumentation
    # configuration, and two under different ids would stop resolving to one.
    with pytest.raises(TypeError, match='id'):
        Instrumentation.from_spec(id='monitoring')  # pyright: ignore[reportCallIssue]

    # Every serializable setting is expressible, including the one the typed signature first missed.
    assert (
        Instrumentation.from_spec(include_model_request_parameters=False).settings.include_model_request_parameters
        is False
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_instrumentation_capability_explicit(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """Test using Instrumentation as an explicit capability (not via instrument=True)."""
    from pydantic_ai.capabilities.instrumentation import Instrumentation

    instrumentation = Instrumentation(settings=InstrumentationSettings())
    agent = Agent(model=TestModel(), capabilities=[instrumentation])

    result = agent.run_sync('Hello')
    assert result.output == snapshot('success (no tool calls)')

    summary = get_logfire_summary()
    assert summary.traces == snapshot(
        [
            {
                'id': 0,
                'name': 'invoke_agent agent',
                'message': 'agent run',
                'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
            }
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_instrument_all_skipped_when_capability_already_present(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """`Agent.instrument_all(...)` must not stack a second `Instrumentation` capability when the
    user already added one via `capabilities=[...]` — otherwise spans would be emitted twice.

    Guarded by the `has_capability_type(..., InstrumentationCap)` check in `Agent.iter`.
    """
    from pydantic_ai.capabilities.instrumentation import Instrumentation

    Agent.instrument_all(True)
    try:
        agent = Agent(model=TestModel(), capabilities=[Instrumentation(settings=InstrumentationSettings())])
        result = agent.run_sync('Hello')
        assert result.output == snapshot('success (no tool calls)')

        summary = get_logfire_summary()
        # One `agent run` span, not two.
        assert summary.traces == snapshot(
            [
                {
                    'id': 0,
                    'name': 'invoke_agent agent',
                    'message': 'agent run',
                    'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
                }
            ]
        )
    finally:
        Agent.instrument_all(False)


@dataclass
class _SeenInstrumentation:
    tracer: Any
    include_content: bool
    version: int


def _seen(ctx: RunContext[Any]) -> _SeenInstrumentation:
    return _SeenInstrumentation(ctx.tracer, ctx.trace_include_content, ctx.instrumentation_version)


@dataclass
class _ObserveForRun(AbstractCapability[Any]):
    """Records what a `for_run` hook sees of the run's instrumentation."""

    seen: list[_SeenInstrumentation]

    async def for_run(self, ctx: RunContext[Any]) -> _ObserveForRun:
        self.seen.append(_seen(ctx))
        return self


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('explicit_on', [None, 'agent', 'run'])
def test_run_context_instrumentation_follows_the_capability_that_instruments_the_run(
    explicit_on: Literal['agent', 'run'] | None,
) -> None:
    """An explicit `Instrumentation` capability replaces the `instrument_all()` one, so `RunContext` describes it.

    Its `tracer`, `trace_include_content` and `instrumentation_version` are what the run's spans use, both
    in `for_run` hooks and in the context a tool gets later in the run. Without one, `instrument_all()`'s
    settings still apply.
    """
    implicit = InstrumentationSettings(include_content=True, tracer_provider=TracerProvider())
    explicit = InstrumentationSettings(include_content=False, version=6, tracer_provider=TracerProvider())
    expected = implicit if explicit_on is None else explicit

    for_run_seen: list[_SeenInstrumentation] = []
    agent_capabilities: list[AbstractCapability[Any]] = [_ObserveForRun(for_run_seen)]
    run_capabilities: list[AbstractCapability[Any]] = []
    if explicit_on == 'agent':
        agent_capabilities.append(Instrumentation(settings=explicit))
    elif explicit_on == 'run':
        run_capabilities.append(Instrumentation(settings=explicit))

    Agent.instrument_all(implicit)
    try:
        agent = Agent(TestModel(), capabilities=agent_capabilities)
        tool_seen: list[_SeenInstrumentation] = []

        @agent.tool
        def peek(ctx: RunContext[Any]) -> str:
            tool_seen.append(_seen(ctx))
            return 'ok'

        agent.run_sync('hi', capabilities=run_capabilities)
    finally:
        Agent.instrument_all(False)

    assert implicit.tracer is not explicit.tracer
    expected_seen = _SeenInstrumentation(expected.tracer, expected.include_content, expected.version)
    assert for_run_seen == [expected_seen]
    assert tool_seen == [expected_seen]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_context_instrumentation_follows_a_capability_function_instrumentation() -> None:
    """An `Instrumentation` only a capability function's `for_run` returns still instruments the run, so the
    context the run's tools get describes it too, even though it couldn't be known before `for_run`."""
    implicit_provider = TracerProvider()
    implicit_exporter = InMemorySpanExporter()
    implicit_provider.add_span_processor(SimpleSpanProcessor(implicit_exporter))
    dynamic_provider = TracerProvider()
    dynamic_exporter = InMemorySpanExporter()
    dynamic_provider.add_span_processor(SimpleSpanProcessor(dynamic_exporter))
    dynamic = InstrumentationSettings(include_content=False, version=6, tracer_provider=dynamic_provider)

    Agent.instrument_all(InstrumentationSettings(include_content=True, tracer_provider=implicit_provider))
    try:
        agent = Agent(TestModel())
        tool_seen: list[_SeenInstrumentation] = []

        @agent.tool
        def peek(ctx: RunContext[Any]) -> str:
            tool_seen.append(_seen(ctx))
            return 'ok'

        agent.run_sync('hi', capabilities=[lambda ctx: Instrumentation(settings=dynamic)])
    finally:
        Agent.instrument_all(False)

    assert tool_seen == [_SeenInstrumentation(dynamic.tracer, False, 6)]
    # The capability function's `Instrumentation` is the one that opened the run's spans.
    assert implicit_exporter.get_finished_spans() == ()
    assert [span.name for span in dynamic_exporter.get_finished_spans()] == snapshot(
        ['chat test', 'execute_tool peek', 'chat test', 'invoke_agent agent']
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_agent_with_user_provided_instrumented_model(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """If a user explicitly hands an `InstrumentedModel` to `Agent(model=...)`, its
    settings drive the agent's instrumentation — the model is unwrapped and the
    `Instrumentation` capability emits the spans.
    """
    from pydantic_ai.models.instrumented import InstrumentedModel

    settings = InstrumentationSettings()
    agent = Agent(model=InstrumentedModel(TestModel(), settings))

    result = agent.run_sync('Hello')
    assert result.output == snapshot('success (no tool calls)')

    summary = get_logfire_summary()
    assert summary.traces == snapshot(
        [
            {
                'id': 0,
                'name': 'invoke_agent agent',
                'message': 'agent run',
                'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
            }
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_agent_instrument_setter(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """`agent.instrument = settings` configures instrumentation post-construction.

    This is the path `logfire.instrument_pydantic_ai(agent)` uses on its `Agent` branch.
    """
    agent = Agent(model=TestModel())
    assert agent.instrument is None
    settings = InstrumentationSettings()
    agent.instrument = settings
    assert agent.instrument is settings

    result = agent.run_sync('Hello')
    assert result.output == snapshot('success (no tool calls)')

    summary = get_logfire_summary()
    assert summary.traces == snapshot(
        [
            {
                'id': 0,
                'name': 'invoke_agent agent',
                'message': 'agent run',
                'children': [{'id': 1, 'name': 'chat test', 'message': 'chat test'}],
            }
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_instrumentation_capability_template_description(
    capfire: CaptureLogfire,
) -> None:
    """Test that TemplateStr descriptions are rendered in agent run spans."""
    # `TemplateStr` rendering requires the `[spec]` extra (pydantic-handlebars); not in default v2 deps.
    pytest.importorskip('pydantic_handlebars')
    from dataclasses import dataclass

    from pydantic_ai._template import TemplateStr
    from pydantic_ai.capabilities.instrumentation import Instrumentation

    @dataclass
    class MyDeps:
        name: str

    instrumentation = Instrumentation(settings=InstrumentationSettings())
    agent = Agent(
        model=TestModel(),
        capabilities=[instrumentation],
        description=TemplateStr('Agent for {{name}}'),
        deps_type=MyDeps,
    )

    result = agent.run_sync('Hello', deps=MyDeps(name='testing'))
    assert result.output == snapshot('success (no tool calls)')

    spans = strip_logfire_metrics(capfire.exporter.exported_spans_as_dict(parse_json_attributes=True))
    agent_span = spans[-1]  # outermost span is the agent run
    assert agent_span['attributes']['gen_ai.agent.description'] == snapshot('Agent for testing')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_instrumentation_capability_with_noop_tracer() -> None:
    """When the configured tracer provider is a no-op, model-request spans skip
    attribute population entirely. Regression coverage for the non-recording
    branch in `Instrumentation.wrap_model_request`."""
    from opentelemetry.trace import NoOpTracerProvider

    agent = Agent(
        model=TestModel(),
        capabilities=[Instrumentation(settings=InstrumentationSettings(tracer_provider=NoOpTracerProvider()))],
    )
    result = await agent.run('hello')
    assert result.output == snapshot('success (no tool calls)')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_instrumentation_error_path_with_noop_tracer() -> None:
    """A deferred model-request error under a no-op tracer skips input attribute population."""
    from opentelemetry.trace import NoOpTracerProvider

    class FailBeforeModelRequest(AbstractCapability[Any]):
        async def before_model_request(self, ctx: RunContext[Any], request_context: Any) -> Any:
            raise RuntimeError('boom')

    agent = Agent(
        model=TestModel(),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(tracer_provider=NoOpTracerProvider())),
            FailBeforeModelRequest(),
        ],
    )

    with pytest.raises(RuntimeError, match='boom'):
        await agent.run('hello')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_instrument_combines_with_outermost_and_innermost_capabilities() -> None:
    """Auto-prepending `Instrumentation` must not wrap a `CombinedCapability` that
    already contains both an outermost and innermost cap — the wrap would force
    `_effective_ordering` to merge those positions and raise "Conflicting positions".
    """
    from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering

    class OutermostCap(AbstractCapability[Any]):
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position='outermost')

        async def before_run(self, ctx: RunContext[Any]) -> None:
            pass

    class InnermostCap(AbstractCapability[Any]):
        def get_ordering(self) -> CapabilityOrdering:
            return CapabilityOrdering(position='innermost')

        async def before_run(self, ctx: RunContext[Any]) -> None:
            pass

    agent = Agent(
        model=TestModel(),
        capabilities=[OutermostCap(), InnermostCap(), Instrumentation(settings=InstrumentationSettings())],
    )
    result = await agent.run('hello')
    assert result.output == snapshot('success (no tool calls)')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_output_function_call_deferred_recorded_as_error(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """An output function raising `CallDeferred` is recorded as a regular error on the
    `wrap_output_process` span — that hook reserves the deferral-attribute path for
    real tool executions (`wrap_tool_execute`)."""

    def defer_text(text: str) -> str:
        from pydantic_ai.exceptions import CallDeferred

        raise CallDeferred()

    def call_text_response(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(content='hi')])

    from pydantic_ai.exceptions import CallDeferred

    my_agent = Agent(
        model=FunctionModel(call_text_response), capabilities=[Instrumentation(settings=InstrumentationSettings())]
    )
    with pytest.raises(CallDeferred):
        my_agent.run_sync('anything', output_type=TextOutput(defer_text))

    summary = get_logfire_summary()
    [span_attrs] = [attrs for attrs in summary.attributes.values() if attrs.get('gen_ai.tool.name') == 'defer_text']
    # The span was recorded with ERROR status — the standard exception path,
    # not the deferral-attribute path that `wrap_tool_execute` uses.
    assert span_attrs.get('logfire.level_num', 0) >= 17  # error level
    assert 'pydantic_ai.tool.deferral.name' not in span_attrs


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_a_settled_stream_keeps_its_traceparent_after_the_stream_is_gone(capfire: CaptureLogfire) -> None:
    """The trace context has to be captured at completion, not read when `result` is accessed.

    A settled [`AgentRunResult`][pydantic_ai.run.AgentRunResult] is for handing a run to code that
    outlives the stream, and by then the agent run span has closed and there is no ambient context
    left to read.
    """
    agent = Agent(TestModel(custom_output_text='streamed'), capabilities=[Instrumentation()])

    async with agent.run_stream('Stream this') as streamed:
        await streamed.get_output()
        inside = streamed.result

    outside = streamed.result

    assert outside._traceparent(required=False) == inside._traceparent(required=False)  # pyright: ignore[reportPrivateUsage]
    assert outside._traceparent(required=False) is not None  # pyright: ignore[reportPrivateUsage]

    # And it survives the round-trip the serialized shape exists for.
    adapter = TypeAdapter(AgentRunResult[str])
    reloaded = adapter.validate_json(adapter.dump_json(outside))
    assert reloaded._traceparent(required=False) == outside._traceparent(required=False)  # pyright: ignore[reportPrivateUsage]


# Name, `exception.type` and `exception.escaped` of each event, in order. Tool spans record their own
# exceptions as escaped; the run span stands in for the OTel SDK's `use_span`, which does not.
_EXPECTED_EXCEPTION_EVENTS: dict[str, list[tuple[str, str, str]]] = {
    'retry': [
        ('execute_tool my_tool', 'pydantic_ai.exceptions.ToolRetryError', 'True'),
        ('execute_tool my_tool', 'pydantic_ai.exceptions.ToolRetriesExceeded', 'True'),
        ('invoke_agent agent', 'pydantic_ai.exceptions.ToolRetriesExceeded', 'False'),
    ],
    'failed': [
        ('execute_tool my_tool', 'pydantic_ai.exceptions.ToolFailedError', 'True'),
        ('execute_tool my_tool', 'pydantic_ai.exceptions.ToolFailedError', 'True'),
    ],
    'exception': [
        ('execute_tool my_tool', 'ValueError', 'True'),
        ('invoke_agent agent', 'ValueError', 'False'),
    ],
}


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('include_content', [True, False])
@pytest.mark.parametrize('failure', ['retry', 'failed', 'exception'])
def test_exception_events_honor_include_content(
    capfire: CaptureLogfire, include_content: bool, failure: Literal['retry', 'failed', 'exception']
) -> None:
    """Exception events on tool and agent run spans carry a message and stack trace only when content is included.

    A `ToolRetryError` or `ToolFailedError` message is the retry prompt or failed result the model sees.
    When a tool runs out of retries, the `UnexpectedModelBehavior` that ends the run is chained from the
    last retry, and the OTel SDK's stack trace formatting repeats the cause's text on the second tool span
    and on the run span (the test exporter trims stack traces, so only the message is checked here). A
    plain exception from tool code is user-authored but may quote arguments, so it is treated the same
    way. With `include_content=False`, every event keeps only the exception type.
    """
    model_calls = 0

    def call_tool(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        nonlocal model_calls
        model_calls += 1
        if model_calls <= 2:
            return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 1})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(call_tool),
        retries=1,
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=include_content))],
    )

    @agent.tool_plain
    def my_tool(x: int) -> str:
        if failure == 'retry':
            raise ModelRetry('retry-secret')
        elif failure == 'failed':
            raise ToolFailed('failed-secret')
        else:
            raise ValueError('exception-secret')

    if failure == 'failed':
        agent.run_sync('Use the tool')
    else:
        with pytest.raises(UnexpectedModelBehavior if failure == 'retry' else ValueError):
            agent.run_sync('Use the tool')

    spans = capfire.exporter.exported_spans_as_dict()
    events = [
        (span['name'], event['attributes'])
        for span in spans
        for event in span.get('events', [])
        if event['name'] == 'exception'
    ]
    assert [
        (name, attributes['exception.type'], attributes['exception.escaped']) for name, attributes in events
    ] == _EXPECTED_EXCEPTION_EVENTS[failure]
    if include_content:
        assert all({'exception.message', 'exception.stacktrace'} <= set(attributes) for _, attributes in events)
        assert 'secret' in events[0][1]['exception.message']
    else:
        assert all(set(attributes) == {'exception.type', 'exception.escaped'} for _, attributes in events)
        assert 'secret' not in str(spans)

    # The run span's status description repeats the exception message, and is not part of the
    # exported span dicts above, so it is checked separately.
    errored = [span for span in capfire.exporter.exported_spans if span.status.status_code is StatusCode.ERROR]
    assert [span.name for span in errored] == [name for name, _, _ in _EXPECTED_EXCEPTION_EVENTS[failure]]
    # Only the run span carries a description: `use_span` set one, the tool spans never did.
    assert [span.status.description for span in errored] == [
        (IsStr(regex=r'\w+: [\s\S]+') if include_content else None) if name.startswith('invoke_agent') else None
        for name, _, _ in _EXPECTED_EXCEPTION_EVENTS[failure]
    ]
    if include_content and failure == 'exception':
        # Pinned exactly, because the promise is to reproduce the SDK's `f'{type(e).__name__}: {e}'`.
        assert errored[-1].status.description == 'ValueError: exception-secret'


class _Interrupted(BaseException):
    """Stands in for a cancellation: raised by tool code, not an `Exception`."""


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_leaves_base_exceptions_unrecorded(capfire: CaptureLogfire) -> None:
    """A `BaseException` escaping the run stays off the run span.

    Recording the run span's exceptions in the run body rather than leaving it to `use_span` has to
    keep that function's rule that only `Exception` is recorded: a cancellation is control flow, not
    an error, and should not start showing up as a recorded exception on every interrupted run.
    """

    def call_tool(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('my_tool', {})])

    agent = Agent(FunctionModel(call_tool), capabilities=[Instrumentation()])

    @agent.tool_plain
    def my_tool() -> str:
        raise _Interrupted

    with pytest.raises(_Interrupted):
        agent.run_sync('Use the tool')

    spans = capfire.exporter.exported_spans_as_dict()
    assert [
        span['name'] for span in spans for event in span.get('events', []) if event['name'] == 'exception'
    ] == snapshot(['execute_tool my_tool'])


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_reports_the_runs_own_usage_not_the_conversations(capfire: CaptureLogfire) -> None:
    """Carrying `usage=` across a conversation must not inflate each run's span.

    `RunUsage` is accumulated into in place, so a run handed the previous run's object would
    otherwise report the conversation's running total, and anything summing agent-run spans would
    count the earlier turns again. The caller's own total is unaffected: that is what they asked
    for by passing it.
    """
    agent = Agent(TestModel(custom_output_text='hi'), capabilities=[Instrumentation()])

    first = agent.run_sync('one')
    second = agent.run_sync('two', message_history=first.all_messages(), usage=first.usage)

    reported = [
        span['attributes']['gen_ai.aggregated_usage.input_tokens']
        for span in capfire.exporter.exported_spans_as_dict()
        if 'gen_ai.aggregated_usage.input_tokens' in span['attributes']
    ]
    assert reported == snapshot([51, 52])
    assert second.usage.input_tokens == snapshot(103)


async def _run_delegating_agent(*, share_usage: bool, sequential: bool, instrument_delegate: bool = True) -> None:
    """Run a parent agent whose tool delegates to a second agent, once per tool call."""

    async def delegate_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Force the two delegate runs to overlap, so a sibling's usage lands inside this run's window.
        await asyncio.sleep(0.05)
        return ModelResponse(parts=[TextPart('joke')], usage=RequestUsage(input_tokens=10, output_tokens=1))

    delegate = Agent(
        FunctionModel(delegate_fn), name='delegate', capabilities=[Instrumentation()] if instrument_delegate else []
    )

    async def parent_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        usage = RequestUsage(input_tokens=1000, output_tokens=5)
        if len(messages) == 1:
            calls = [ToolCallPart('pick', {'n': n}, tool_call_id=str(n)) for n in (1, 2)]
            return ModelResponse(parts=calls, usage=usage)
        return ModelResponse(parts=[TextPart('done')], usage=usage)

    parent = Agent(FunctionModel(parent_fn), name='parent', capabilities=[Instrumentation()])

    @parent.tool(sequential=sequential)
    async def pick(ctx: RunContext[Any], n: int) -> str:
        return (await delegate.run('x', usage=ctx.usage if share_usage else None)).output

    await parent.run('go')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('share_usage', [True, False])
@pytest.mark.parametrize('sequential', [True, False])
async def test_run_span_reports_its_own_usage_under_concurrent_delegation(
    capfire: CaptureLogfire, share_usage: bool, sequential: bool
) -> None:
    """Each agent-run span reports its own requests, whatever the delegates do with the usage object.

    Concurrent delegates handed the parent's `RunUsage` (the `usage=ctx.usage` pattern in
    `docs/multi-agent-applications.md`) overlap in time, so neither the shared object's contents nor
    an end-minus-start delta on it can say which run added what: each delegate would otherwise
    absorb its sibling's tokens, by more the wider the fan-out. Crediting the run that made the
    request instead makes all four combinations agree, and makes the spans sum to the run's total
    rather than counting a delegate's tokens again on the parent that contains it.
    """
    await _run_delegating_agent(share_usage=share_usage, sequential=sequential)

    agent_spans = [
        (span['name'], span['attributes']['gen_ai.aggregated_usage.input_tokens'])
        for span in capfire.exporter.exported_spans_as_dict()
        if span['attributes'].get('gen_ai.operation.name') == 'invoke_agent'
    ]
    assert set(agent_spans) == snapshot({('invoke_agent delegate', 10), ('invoke_agent parent', 2000)})
    # The delegates' tokens are reported once, on the delegates, so summing every agent-run span
    # gives the run's total rather than counting them again on the parent containing them.
    assert sum(tokens for _, tokens in agent_spans) == snapshot(2020)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('share_usage', [True, False])
@pytest.mark.parametrize('sequential', [True, False])
async def test_run_span_excludes_an_uninstrumented_delegates_usage(
    capfire: CaptureLogfire, share_usage: bool, sequential: bool
) -> None:
    """A delegate without a span of its own doesn't report its usage on the caller's.

    The caller's span reports what the caller spent whether or not the runs it starts are
    instrumented: crediting an unspanned delegate's tokens to the nearest instrumented run would
    make that run's span disagree with its own `result.usage`, and look no different from a run
    that really spent that much.
    """
    await _run_delegating_agent(share_usage=share_usage, sequential=sequential, instrument_delegate=False)

    agent_spans = [
        (span['name'], span['attributes']['gen_ai.aggregated_usage.input_tokens'])
        for span in capfire.exporter.exported_spans_as_dict()
        if span['attributes'].get('gen_ai.operation.name') == 'invoke_agent'
    ]
    assert agent_spans == snapshot([('invoke_agent parent', 2000)])


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_nested_delegation_spans_sum_to_the_runs_total(capfire: CaptureLogfire) -> None:
    """Every run in a three-deep tree reports its own requests, so the spans still sum to the total.

    Depth is what separates reporting a run's own usage from reporting its subtree: a leaf's tokens
    belong to one span, not to that span and to each of the runs above it. Both agents here fan out
    to two concurrent children sharing one `RunUsage`, so a leaf's tokens would otherwise be counted
    on the leaf, on both middle runs, and on the top.
    """

    def leaf_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('leaf')], usage=RequestUsage(input_tokens=1))

    leaf = Agent(FunctionModel(leaf_fn), name='leaf', capabilities=[Instrumentation()])

    async def middle_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        usage = RequestUsage(input_tokens=10)
        if len(messages) == 1:
            calls = [ToolCallPart('ask_leaf', {'n': n}, tool_call_id=f'm{n}') for n in (1, 2)]
            return ModelResponse(parts=calls, usage=usage)
        return ModelResponse(parts=[TextPart('middle')], usage=usage)

    middle = Agent(FunctionModel(middle_fn), name='middle', capabilities=[Instrumentation()])

    @middle.tool
    async def ask_leaf(ctx: RunContext[Any], n: int) -> str:
        return (await leaf.run('x', usage=ctx.usage)).output

    async def top_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        usage = RequestUsage(input_tokens=100)
        if len(messages) == 1:
            calls = [ToolCallPart('ask_middle', {'n': n}, tool_call_id=str(n)) for n in (1, 2)]
            return ModelResponse(parts=calls, usage=usage)
        return ModelResponse(parts=[TextPart('top')], usage=usage)

    top = Agent(FunctionModel(top_fn), name='top', capabilities=[Instrumentation()])

    @top.tool
    async def ask_middle(ctx: RunContext[Any], n: int) -> str:
        return (await middle.run('x', usage=ctx.usage)).output

    result = await top.run('go')

    reported: dict[str, list[int]] = {}
    for span in capfire.exporter.exported_spans_as_dict():
        if span['attributes'].get('gen_ai.operation.name') == 'invoke_agent':
            name = span['attributes']['gen_ai.agent.name']
            reported.setdefault(name, []).append(span['attributes']['gen_ai.aggregated_usage.input_tokens'])

    # Each run's own requests: four leaf runs of one, two middle runs of two-by-ten, one top run of
    # two-by-a-hundred. Reporting subtrees instead would put 22 on each middle and 244 on the top.
    assert reported == snapshot({'leaf': [1, 1, 1, 1], 'middle': [20, 20], 'top': [200]})
    assert sum(tokens for tokens_per_run in reported.values() for tokens in tokens_per_run) == snapshot(244)
    assert result.usage.input_tokens == snapshot(244)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_sub_agent_cost_rolls_up_to_the_root_conversation(capfire: CaptureLogfire) -> None:
    """Adding up chat-span tokens by top-level conversation counts every sub-agent's tokens in the chat.

    The middle run gets its own `conversation_id`, as `SubAgents` gives each child, so adding up by
    `gen_ai.conversation.id` alone leaves its tokens out of the chat. Its spans also carry
    `pydantic_ai.root_conversation_id`. The leaf, started from the middle run, reuses the chat's
    `conversation_id`, so like the top-level run its spans don't carry the attribute, and the sum
    uses `gen_ai.conversation.id` for them, as the docs say to.

    This is not a VCR test: it checks which attributes the spans carry, which a recorded provider
    response wouldn't change, and fixed token counts keep the sums easy to check.
    """

    def leaf_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart('leaf')], usage=RequestUsage(input_tokens=1))

    leaf = Agent(FunctionModel(leaf_fn), name='leaf', capabilities=[Instrumentation()])

    def delegating_fn(tool_name: str, tokens: int):
        def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            usage = RequestUsage(input_tokens=tokens)
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart(tool_name, {})], usage=usage)
            return ModelResponse(parts=[TextPart('done')], usage=usage)

        return fn

    middle = Agent(FunctionModel(delegating_fn('ask_leaf', 10)), name='middle', capabilities=[Instrumentation()])

    @middle.tool_plain
    async def ask_leaf() -> str:
        return (await leaf.run('x', conversation_id='chat')).output

    top = Agent(FunctionModel(delegating_fn('ask_middle', 100)), name='top', capabilities=[Instrumentation()])

    @top.tool_plain
    async def ask_middle() -> str:
        return (await middle.run('x', conversation_id='middle-conversation')).output

    await top.run('go', conversation_id='chat')

    cost_by_chat: dict[str, int] = {}
    for span in capfire.exporter.exported_spans_as_dict():
        attributes = span['attributes']
        if attributes.get('gen_ai.operation.name') == 'chat':
            chat = attributes.get('pydantic_ai.root_conversation_id', attributes['gen_ai.conversation.id'])
            cost_by_chat[chat] = cost_by_chat.get(chat, 0) + attributes['gen_ai.usage.input_tokens']
    assert cost_by_chat == snapshot({'chat': 221})

    root_by_run = {
        span['attributes']['gen_ai.agent.name']: span['attributes'].get('pydantic_ai.root_conversation_id')
        for span in capfire.exporter.exported_spans_as_dict()
        if span['attributes'].get('gen_ai.operation.name') == 'invoke_agent'
    }
    assert root_by_run == snapshot({'leaf': None, 'middle': 'chat', 'top': None})
    leaf_chat_roots = {
        span['attributes'].get('pydantic_ai.root_conversation_id')
        for span in capfire.exporter.exported_spans_as_dict()
        if span['attributes'].get('gen_ai.operation.name') == 'chat'
        and span['attributes']['gen_ai.agent.name'] == 'leaf'
    }
    assert leaf_chat_roots == snapshot({None})
    root_by_tool = {
        span['attributes']['gen_ai.tool.name']: span['attributes'].get('pydantic_ai.root_conversation_id')
        for span in capfire.exporter.exported_spans_as_dict()
        if span['attributes'].get('gen_ai.operation.name') == 'execute_tool'
    }
    assert root_by_tool == snapshot({'ask_middle': None, 'ask_leaf': 'chat'})


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_root_conversation_id_ignores_incoming_baggage(capfire: CaptureLogfire) -> None:
    """A top-level conversation ID sent in a request's baggage header doesn't reach the run's spans.

    A web app's OTel setup fills baggage from the `baggage` header of each request, and Logfire
    copies every baggage key onto each span it starts. Without the agent run removing the key, a
    client could make a top-level run's cost count under a conversation it picked. The baggage is
    attached by hand here, as an OTel HTTP integration would.

    This is not a VCR test: it checks which attributes the spans carry, which a recorded provider
    response wouldn't change.
    """
    agent = Agent(TestModel(), name='top', capabilities=[Instrumentation()])

    token = otel_context.attach(otel_baggage.set_baggage('pydantic_ai.root_conversation_id', 'someone-elses-chat'))
    try:
        await agent.run('hi', conversation_id='chat')
    finally:
        otel_context.detach(token)

    spans = capfire.exporter.exported_spans_as_dict()
    assert [
        (
            span['name'],
            span['attributes'].get('gen_ai.conversation.id'),
            span['attributes'].get('pydantic_ai.root_conversation_id'),
        )
        for span in spans
    ] == snapshot([('chat test', 'chat', None), ('invoke_agent top', 'chat', None)])


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('include_content', [True, False])
async def test_model_request_exception_events_honor_include_content(
    capfire: CaptureLogfire, include_content: bool, stream: bool
) -> None:
    """The model request span follows the same rule as the tool and agent run spans.

    A provider error carries the response body in its message -- providers echo request content
    into those, moderation and invalid-content responses in particular -- so the exception event
    and the status description on the `chat` span have to follow the setting like the rest.

    This is not a VCR test: it checks what the spans keep of an error, which a recorded provider response wouldn't
    change.
    """

    def fail(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status_code=400, model_name='fn', body='invalid content: prompt-secret')

    async def fail_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        fail(messages, info)
        yield ''  # pragma: no cover

    agent = Agent(
        FunctionModel(fail, stream_function=fail_stream),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_content=include_content))],
    )

    with pytest.raises(ModelHTTPError):
        if stream:
            async with agent.run_stream('Hello') as result:
                await result.get_output()
        else:
            await agent.run('Hello')

    spans = capfire.exporter.exported_spans_as_dict()
    events = [
        (span['name'], event['attributes'])
        for span in spans
        for event in span.get('events', [])
        if event['name'] == 'exception'
    ]
    assert [(name, attributes['exception.type'], attributes['exception.escaped']) for name, attributes in events] == [
        ('chat function:fail:fail_stream', 'pydantic_ai.exceptions.ModelHTTPError', 'False'),
        ('invoke_agent agent', 'pydantic_ai.exceptions.ModelHTTPError', 'False'),
    ]
    descriptions = [span.status.description for span in capfire.exporter.exported_spans if span.status.description]
    if include_content:
        assert all({'exception.message', 'exception.stacktrace'} <= set(attributes) for _, attributes in events)
        assert 'secret' in events[0][1]['exception.message']
        assert descriptions == [IsStr(regex=r'\w+: [\s\S]+')] * 2
    else:
        assert all(set(attributes) == {'exception.type', 'exception.escaped'} for _, attributes in events)
        assert 'secret' not in str(spans)
        assert descriptions == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_run_span_records_failures_from_its_own_finalization(capfire: CaptureLogfire) -> None:
    """The run span's finalization is inside the scope `use_span` used to cover.

    `record_exception=False` / `set_status_on_exception=False` switch the SDK's recording off for
    the whole span, so the stand-in has to wrap the whole span body rather than just the run. With
    warnings raised as errors the end-of-run mutation warning comes out of the `finally`, and the
    span still has to end up ERROR with the exception recorded on it.
    """

    def model_function(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('corrupt_history', {}, tool_call_id='call_1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(model=FunctionModel(model_function), capabilities=[Instrumentation()])

    @agent.tool
    async def corrupt_history(ctx: RunContext) -> str:
        first_part = ctx.messages[0].parts[0]
        assert isinstance(first_part, UserPromptPart)
        first_part.content = 'mutated prompt'
        return 'ok'

    with warnings.catch_warnings():
        warnings.simplefilter('error', MessageHistoryMutatedWarning)
        with pytest.raises(MessageHistoryMutatedWarning):
            await agent.run('original prompt')

    [run_span] = [
        span
        for span in capfire.exporter.exported_spans
        # Logfire exports a pending span alongside the real one; only the latter carries the status.
        if span.name.startswith('invoke_agent') and (span.attributes or {}).get('logfire.span_type') != 'pending_span'
    ]
    assert run_span.status.status_code is StatusCode.ERROR
    assert [event.name for event in run_span.events] == ['exception']


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_exception_recording_skipped_when_span_is_not_recording() -> None:
    """`use_span` left a non-recording span's exception alone, and so does the stand-in.

    The SDK formats the traceback before `add_event` discards it, so recording on a sampled-out
    span would surface a `__str__` failure in place of the error that actually happened.
    """

    class Unformattable(Exception):
        def __str__(self) -> str:
            raise RuntimeError('formatting blew up')

    def boom(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise Unformattable

    agent = Agent(
        FunctionModel(boom),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(tracer_provider=TracerProvider(sampler=ALWAYS_OFF)))
        ],
    )
    with pytest.raises(Unformattable):
        agent.run_sync('hello')


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_model_request_attributes_are_not_serialized_when_span_is_not_recording() -> None:
    """A sampled-out request span drops its attributes, so the request isn't serialized for it."""
    serializations: list[str] = []

    class Tracked(BaseModel):
        @model_serializer
        def serialize(self) -> str:
            serializations.append('tracked')
            return 'tracked'

    agent = Agent(
        TestModel(call_tools=[]),
        capabilities=[
            Instrumentation(settings=InstrumentationSettings(tracer_provider=TracerProvider(sampler=ALWAYS_OFF)))
        ],
    )

    @agent.tool_plain(metadata={'tracked': Tracked()})
    def get_weather(city: str) -> str:
        return city  # pragma: no cover

    assert agent.run_sync('hello').output == 'success (no tool calls)'
    assert serializations == []


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_reports_the_runs_own_usage_when_a_conversation_carries_the_total(
    capfire: CaptureLogfire,
) -> None:
    """`conversation=` is the other way a run is handed a non-zero starting usage.

    A `Conversation` carries the running total so `UsageLimits` can budget the whole conversation,
    which means the second run starts from the first run's tokens exactly as `usage=` does. The
    span has to report what this run added either way, or a conversation's spend stops being the
    sum of its runs.
    """
    agent = Agent(TestModel(custom_output_text='hi'), capabilities=[Instrumentation()])

    first = agent.run_sync('one', conversation=Conversation())
    second = agent.run_sync('two', conversation=first.conversation)

    reported = [
        span['attributes']['gen_ai.aggregated_usage.input_tokens']
        for span in capfire.exporter.exported_spans_as_dict()
        if 'gen_ai.aggregated_usage.input_tokens' in span['attributes']
    ]
    assert reported == snapshot([51, 52])
    assert second.conversation.usage.input_tokens == snapshot(103)


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_retried_tool_and_output_spans_carry_the_retry_attributes(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """A span whose call or output has to be made again says why and which attempt that is.

    A tool's own `ModelRetry` reaches the span already wrapped as the retry; one a hook raises, and one
    an output function raises, is turned into the retry outside the span, so its attempt is the next on
    the counter the span's `RunContext` reports.
    """
    hook_calls = 0

    def respond(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        step = len([m for m in messages if isinstance(m, ModelResponse)])
        if step == 0:
            return ModelResponse(parts=[ToolCallPart('flaky', {}, tool_call_id='c1')])
        if step == 1:
            return ModelResponse(parts=[ToolCallPart('hooked', {}, tool_call_id='c2')])
        return ModelResponse(parts=[TextPart('bad' if step == 2 else 'good')])

    def shout(text: str) -> str:
        if text == 'bad':
            raise ModelRetry('the answer has to be good')
        return text.upper()

    hooks = Hooks()

    @hooks.on.after_tool_execute
    async def reject_once(
        ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any, result: Any
    ):
        nonlocal hook_calls
        if call.tool_name == 'hooked':
            hook_calls += 1
            if hook_calls == 1:
                raise ModelRetry('hook says no')
        return result

    agent = Agent(
        FunctionModel(respond),
        output_type=TextOutput(shout),
        retries={'tools': 2, 'output': 3},
        capabilities=[Instrumentation(settings=InstrumentationSettings()), hooks],
    )
    flaky_calls = 0

    @agent.tool_plain
    def flaky() -> str:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls == 1:
            raise ModelRetry('try again')
        return 'ok'  # pragma: no cover

    @agent.tool_plain
    def hooked() -> str:
        return 'ok'

    assert agent.run_sync('go').output == 'GOOD'

    retry_attributes = [
        {key: value for key, value in attributes.items() if '.retry.' in key}
        for attributes in get_logfire_summary().attributes.values()
        if attributes.get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert [attributes for attributes in retry_attributes if attributes] == snapshot(
        [
            {
                'pydantic_ai.tool.retry.cause': 'model_retry',
                'pydantic_ai.tool.retry.attempt': 1,
                'pydantic_ai.tool.retry.max_retries': 2,
            },
            {
                'pydantic_ai.tool.retry.cause': 'model_retry',
                'pydantic_ai.tool.retry.attempt': 1,
                'pydantic_ai.tool.retry.max_retries': 2,
            },
            {
                'pydantic_ai.output.retry.cause': 'model_retry',
                'pydantic_ai.output.retry.attempt': 1,
                'pydantic_ai.output.retry.max_retries': 3,
            },
        ]
    )


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_a_retry_past_the_budget_records_its_cause_alone(
    get_logfire_summary: Callable[[], LogfireSummary],
) -> None:
    """A failure past the budget ends the run instead of retrying, so its span claims no attempt."""

    def respond(messages: list[ModelMessage], _: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('hooked', {}, tool_call_id='c1')])

    hooks = Hooks()

    @hooks.on.after_tool_execute
    async def reject(ctx: RunContext[None], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any, result: Any):
        raise ModelRetry('hook says no')

    agent = Agent(
        FunctionModel(respond),
        retries={'tools': 0},
        capabilities=[Instrumentation(settings=InstrumentationSettings()), hooks],
    )

    @agent.tool_plain
    def hooked() -> str:
        return 'ok'

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries'):
        agent.run_sync('go')

    [tool_span] = [
        attributes
        for attributes in get_logfire_summary().attributes.values()
        if attributes.get('gen_ai.operation.name') == 'execute_tool'
    ]
    assert {key: value for key, value in tool_span.items() if '.retry.' in key} == {
        'pydantic_ai.tool.retry.cause': 'model_retry'
    }


def _sends(messages: list[ModelMessage], prompt: str) -> bool:
    """Whether the request being sent carries `prompt`, as a user prompt or as what a tool returned."""
    return any(
        isinstance(part, UserPromptPart | ToolReturnPart) and part.content == prompt for part in messages[-1].parts
    )


def _answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # A provider rejects an empty request, as when the history repair drops every part of one.
    if _sends(messages, 'fail') or not messages[-1].parts:
        raise RuntimeError('the model failed')
    if _sends(messages, 'call a tool'):
        return ModelResponse(parts=[ToolCallPart('a_tool')])
    if _sends(messages, 'call a tool, then fail'):
        return ModelResponse(parts=[ToolCallPart('returns_fail')])
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {'response': 1})])
    return ModelResponse(parts=[TextPart('an answer')])


def a_tool() -> str:
    return 'done'


def returns_fail() -> str:
    return 'fail'


def copy_messages(messages: list[ModelMessage]) -> list[ModelMessage]:
    return copy.deepcopy(messages)


fails_before_run = Hooks()


@fails_before_run.on.before_run
async def _fail_before_run(ctx: RunContext[None]) -> None:
    if ctx.prompt == 'fail':
        raise RuntimeError('before_run failed')


@dataclass(frozen=True)
class RunSpanIndexCase:
    id: str
    prompts: tuple[str | None, ...]
    """One run per prompt, each given the previous run's messages; the span checked is the last run's."""
    expected_index: int | None
    """`None` when the span leaves `pydantic_ai.new_message_index` out, which reads as 0."""
    failed_run_tail: list[object] | None = None
    """`pydantic_ai.all_messages` from the index on, for a last run that fails.

    A last run that succeeds is checked against its `new_messages()` instead.
    """
    history: tuple[ModelMessage, ...] = ()
    system_prompt: str | tuple[str, ...] = ()
    output_type: type[str] | type[int] = str
    capabilities: tuple[AbstractCapability[object], ...] = ()
    marks: tuple[pytest.MarkDecorator, ...] = ()


RUN_SPAN_INDEX_CASES = [
    RunSpanIndexCase(
        # The system prompt and the user prompt of the first request make two `all_messages` entries.
        id='system-prompt-second-run',
        prompts=('question 1', 'question 2'),
        system_prompt='Be brief.',
        expected_index=3,
    ),
    RunSpanIndexCase(
        # Each run's prompt merges into the request that returned the previous run's output.
        id='structured-output-third-run',
        prompts=('question 1', 'question 2', 'question 3'),
        output_type=int,
        expected_index=5,
    ),
    RunSpanIndexCase(
        # The processor drops the earlier run, so every message recorded is this run's.
        id='history-processor-trims-earlier-runs',
        prompts=('question 1', 'question 2'),
        capabilities=(ProcessHistory(lambda messages: messages[-1:]),),
        expected_index=None,
        marks=(pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST),),
    ),
    RunSpanIndexCase(
        id='resumed-without-prompt',
        prompts=(None,),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
            ModelRequest(parts=[UserPromptPart('question 2')]),
        ),
        expected_index=3,
    ),
    # A failed run records the last request it sent, so the index is where the run's own messages start
    # in that request.
    RunSpanIndexCase(
        # The resumed request is the history the run was given, so the run added nothing.
        id='resumed-without-prompt-model-fails',
        prompts=(None,),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
            ModelRequest(parts=[UserPromptPart('fail')]),
        ),
        expected_index=3,
        failed_run_tail=[],
    ),
    RunSpanIndexCase(
        # The processor drops the tool call this run added, the history repair then drops its orphaned
        # tool return, and the model fails on the empty request: nothing the run added is recorded.
        id='history-processor-drops-the-runs-tool-call-model-fails',
        prompts=('call a tool',),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
        ),
        capabilities=(ProcessHistory(lambda messages: [*messages[:2], *messages[2:][-1:]]),),
        expected_index=2,
        failed_run_tail=[],
        marks=(pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST),),
    ),
    RunSpanIndexCase(
        # The earlier run's system prompt and user prompt make two entries.
        id='system-prompt-second-run-model-fails',
        prompts=('question 1', 'fail'),
        system_prompt='Be brief.',
        expected_index=3,
        failed_run_tail=[{'role': 'user', 'parts': [{'type': 'text', 'content': 'fail'}]}],
    ),
    RunSpanIndexCase(
        # The request merges this run's prompt into the one that returned the earlier run's output.
        id='structured-output-second-run-model-fails',
        prompts=('question 1', 'fail'),
        output_type=int,
        expected_index=2,
        failed_run_tail=[
            {
                'role': 'user',
                'parts': [
                    {
                        'type': 'tool_call_response',
                        'id': IsStr(),
                        'name': 'final_result',
                        'result': 'Final result processed.',
                    },
                    {'type': 'text', 'content': 'fail'},
                ],
            }
        ],
    ),
    RunSpanIndexCase(
        # The processor drops the earlier run, so every message recorded is this run's.
        id='history-processor-trims-earlier-runs-model-fails',
        prompts=('question 1', 'fail'),
        capabilities=(ProcessHistory(lambda messages: messages[-1:]),),
        expected_index=None,
        failed_run_tail=[{'role': 'user', 'parts': [{'type': 'text', 'content': 'fail'}]}],
        marks=(pytest.mark.moves_cache_prefix(reason=HOOK_REWRITES_REQUEST),),
    ),
    RunSpanIndexCase(
        # The resumed request is history the run was given, after a request that makes two entries.
        id='resumed-without-prompt-system-prompt-model-fails',
        prompts=(None,),
        history=(
            ModelRequest(parts=[SystemPromptPart('Be brief.'), UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
            ModelRequest(parts=[UserPromptPart('fail')]),
        ),
        system_prompt='Be brief.',
        expected_index=4,
        failed_run_tail=[],
    ),
    RunSpanIndexCase(
        # The request holds copies of the run's parts, which still carry its `run_id`.
        id='history-processor-copies-messages-model-fails',
        prompts=('question 1', 'fail'),
        capabilities=(ProcessHistory(copy_messages),),
        expected_index=2,
        failed_run_tail=[{'role': 'user', 'parts': [{'type': 'text', 'content': 'fail'}]}],
    ),
    RunSpanIndexCase(
        # The copied resumed request carries this run's `run_id`, but the run was given it.
        id='resumed-without-prompt-history-processor-copies-messages-model-fails',
        prompts=(None,),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
            ModelRequest(parts=[UserPromptPart('fail')]),
        ),
        capabilities=(ProcessHistory(copy_messages),),
        expected_index=3,
        failed_run_tail=[],
    ),
    RunSpanIndexCase(
        # The processor rebuilds every message without its `run_id` or the run's parts, so the run's messages
        # start where the run started.
        id='history-processor-rebuilds-messages-tool-then-model-fails',
        prompts=('call a tool, then fail',),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
        ),
        capabilities=(
            ProcessHistory(
                lambda messages: [
                    ModelRequest(parts=copy.deepcopy(message.parts))
                    if isinstance(message, ModelRequest)
                    else ModelResponse(parts=copy.deepcopy(message.parts))
                    for message in messages
                ]
            ),
        ),
        expected_index=2,
        failed_run_tail=[
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'call a tool, then fail'}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call', 'id': IsStr(), 'name': 'returns_fail'}]},
            {
                'role': 'user',
                'parts': [{'type': 'tool_call_response', 'id': IsStr(), 'name': 'returns_fail', 'result': 'fail'}],
            },
        ],
    ),
    RunSpanIndexCase(
        # The processor rebuilds the requests that hold a user prompt, so the run's first request carries neither its
        # `run_id` nor its parts, while the response after it still holds the run's parts.
        id='history-processor-rebuilds-prompt-requests-tool-then-model-fails',
        prompts=('call a tool, then fail',),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
        ),
        capabilities=(
            ProcessHistory(
                lambda messages: [
                    ModelRequest(parts=copy.deepcopy(message.parts))
                    if isinstance(message, ModelRequest)
                    and any(isinstance(part, UserPromptPart) for part in message.parts)
                    else message
                    for message in messages
                ]
            ),
        ),
        expected_index=2,
        failed_run_tail=[
            {'role': 'user', 'parts': [{'type': 'text', 'content': 'call a tool, then fail'}]},
            {'role': 'assistant', 'parts': [{'type': 'tool_call', 'id': IsStr(), 'name': 'returns_fail'}]},
            {
                'role': 'user',
                'parts': [{'type': 'tool_call_response', 'id': IsStr(), 'name': 'returns_fail', 'result': 'fail'}],
            },
        ],
    ),
    RunSpanIndexCase(
        # The processor puts two messages ahead of the history, so the run's messages start after four.
        id='history-processor-prepends-messages-model-fails',
        prompts=('fail',),
        history=(
            ModelRequest(parts=[UserPromptPart('question 1')]),
            ModelResponse(parts=[TextPart('an answer')]),
        ),
        capabilities=(
            ProcessHistory(
                lambda messages: [
                    ModelRequest(parts=[UserPromptPart('background')]),
                    ModelResponse(parts=[TextPart('noted')]),
                    *messages[:],
                ]
            ),
        ),
        expected_index=4,
        failed_run_tail=[{'role': 'user', 'parts': [{'type': 'text', 'content': 'fail'}]}],
    ),
    RunSpanIndexCase(
        # The run fails before its first request, so only the history it was given is recorded.
        id='system-prompt-second-run-fails-before-first-request',
        prompts=('question 1', 'fail'),
        system_prompt='Be brief.',
        capabilities=(fails_before_run,),
        expected_index=3,
        failed_run_tail=[],
    ),
]


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('case', [pytest.param(case, id=case.id, marks=case.marks) for case in RUN_SPAN_INDEX_CASES])
def test_run_span_new_message_index(
    case: RunSpanIndexCase, capfire: CaptureLogfire, get_logfire_summary: Callable[[], LogfireSummary]
) -> None:
    """`pydantic_ai.new_message_index` is where the run's own messages start in `pydantic_ai.all_messages`.

    This is not a VCR test: it checks which attributes the run span carries, which a recorded provider
    response wouldn't change.
    """
    settings = InstrumentationSettings()
    agent = Agent(
        FunctionModel(_answer),
        system_prompt=case.system_prompt,
        output_type=case.output_type,
        tools=[a_tool, returns_fail],
        capabilities=[*case.capabilities, Instrumentation(settings=settings)],
    )
    history = list(case.history)
    *earlier_prompts, prompt = case.prompts
    for earlier_prompt in earlier_prompts:
        history = agent.run_sync(earlier_prompt, message_history=history).all_messages()
    capfire.exporter.clear()

    if case.failed_run_tail is None:
        result = agent.run_sync(prompt, message_history=history)
        expected_tail = settings.messages_to_otel_messages(result.new_messages())
    else:
        with pytest.raises(RuntimeError):
            agent.run_sync(prompt, message_history=history)
        expected_tail = case.failed_run_tail

    run_span = get_logfire_summary().attributes[0]
    index = run_span.get('pydantic_ai.new_message_index')
    assert index == case.expected_index
    assert json.loads(run_span['pydantic_ai.all_messages'])[index or 0 :] == expected_tail


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_run_span_converts_each_message_once(capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run span converts its history once, not again for the new messages it counts for the index.

    Each conversion walks every tool result, which for a large one blocks the event loop.
    This is not a VCR test: a recorded provider response cannot show how many times each message is converted.
    """
    converted: list[int] = []
    convert_request = InstrumentationSettings._request_otel_messages  # pyright: ignore[reportPrivateUsage]
    convert_response = InstrumentationSettings._response_otel_message  # pyright: ignore[reportPrivateUsage]

    def counting_request(
        self: InstrumentationSettings, message: ModelRequest, mcp_url_ids: frozenset[str]
    ) -> list[_otel_messages.ChatMessage]:
        converted.append(id(message))
        return convert_request(self, message, mcp_url_ids)

    def counting_response(
        self: InstrumentationSettings, message: ModelResponse, sensitive_names: set[str]
    ) -> _otel_messages.OutputMessage:
        converted.append(id(message))
        return convert_response(self, message, sensitive_names)

    monkeypatch.setattr(InstrumentationSettings, '_request_otel_messages', counting_request)
    monkeypatch.setattr(InstrumentationSettings, '_response_otel_message', counting_response)
    agent = Agent(FunctionModel(_answer), tools=[a_tool], capabilities=[Instrumentation()])
    result = agent.run_sync('call a tool')
    converted.clear()

    result = agent.run_sync('call a tool', message_history=result.all_messages())

    # A message is converted for the `chat` span it goes into, for the run span's `pydantic_ai.all_messages`,
    # and to check the `chat` span's cached copy is not stale. The run's new messages used to be converted
    # once more, to count them for `pydantic_ai.new_message_index`.
    assert [converted.count(id(message)) for message in result.all_messages()] == snapshot([3, 3, 3, 3, 3, 4, 3, 2])


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
@pytest.mark.parametrize('on', ['class', 'base_class', 'instance'])
def test_run_span_passes_an_override_the_whole_history(
    on: Literal['class', 'base_class', 'instance'],
    capfire: CaptureLogfire,
    get_logfire_summary: Callable[[], LogfireSummary],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An override of `messages_to_otel_messages` still converts the run's whole history in one call.

    This is not a VCR test: a recorded provider response cannot observe how a custom converter is invoked.
    """
    default_convert = InstrumentationSettings.messages_to_otel_messages
    recorded: list[_otel_messages.ChatMessage] = []
    seen_lengths: list[int] = []

    def first_message(
        self: InstrumentationSettings, messages: list[ModelMessage], *, mcp_url_ids: frozenset[str] = frozenset()
    ) -> list[_otel_messages.ChatMessage]:
        seen_lengths.append(len(messages))
        # Refills one list, so the whole history's result has to be recorded before the tail is converted.
        recorded[:] = default_convert(self, messages[:1], mcp_url_ids=mcp_url_ids)
        return recorded

    class FirstMessageSettings(InstrumentationSettings):
        messages_to_otel_messages = first_message

    if on == 'base_class':
        monkeypatch.setattr(InstrumentationSettings, 'messages_to_otel_messages', first_message)
    settings = FirstMessageSettings() if on == 'class' else InstrumentationSettings()
    if on == 'instance':
        monkeypatch.setattr(settings, 'messages_to_otel_messages', first_message.__get__(settings))
    agent = Agent(FunctionModel(_answer), capabilities=[Instrumentation(settings=settings)])
    history = agent.run_sync('question 1').all_messages()
    capfire.exporter.clear()
    seen_lengths.clear()

    result = agent.run_sync('question 2', message_history=history)

    assert len(result.all_messages()) in seen_lengths
    run_span = get_logfire_summary().attributes[0]
    assert json.loads(run_span['pydantic_ai.all_messages']) == snapshot(
        [{'role': 'user', 'parts': [{'type': 'text', 'content': 'question 1'}]}]
    )
    assert 'pydantic_ai.new_message_index' not in run_span


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
def test_tool_result_walk_does_not_visit_plain_scalars(
    capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recording a tool result walks its containers, not each plain scalar in them.

    A large result has far more scalars than containers, and the walk runs on the event loop.
    This is not a VCR test: a recorded provider response cannot show how many times the redaction walk is called.
    """
    from pydantic_ai import _instrumentation

    walk = _instrumentation._replace_binary_content  # pyright: ignore[reportPrivateUsage]
    calls = 0
    _P = ParamSpec('_P')
    _R = TypeVar('_R')

    def counting(original: Callable[_P, _R]) -> Callable[_P, _R]:
        def count(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        return count

    monkeypatch.setattr(_instrumentation, '_replace_binary_content', counting(walk))

    def count_calls(rows: int, *, width: int = 1, nested: bool = False) -> int:
        def a_tool() -> list[dict[str, object]]:
            scalars: list[object] = [[i, f'v{i}', None, i / 2, True][i % 5] for i in range(width)]
            row: dict[str, object] = (
                {'values': scalars} if nested else {f'k{i}': scalar for i, scalar in enumerate(scalars)}
            )
            return [dict(row) for _ in range(rows)]

        agent = Agent(
            FunctionModel(_answer),
            tools=[a_tool],
            capabilities=[Instrumentation(settings=InstrumentationSettings(include_binary_content=False))],
        )
        nonlocal calls
        calls = 0
        agent.run_sync('call a tool')
        return calls

    # Wider rows add scalars, not containers, so the walk is called as often for them.
    assert count_calls(3, width=8) == count_calls(3, width=1)
    # Each row adds a call for each container in it, on every walk of the result: one for a flat row,
    # two for a row holding a list.
    per_flat_row = count_calls(4) - count_calls(3)
    assert per_flat_row > 0
    assert count_calls(4, nested=True) - count_calls(3, nested=True) == 2 * per_flat_row


@pytest.mark.skipif(not logfire_installed, reason='logfire not installed')
async def test_agent_run_excludes_message_history(capfire: CaptureLogfire):
    """In an agent run, each model request span records only what was sent since the previous response."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 3:
            return ModelResponse(parts=[ToolCallPart('get_answer', {}, tool_call_id='call_1')])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(
        FunctionModel(respond),
        capabilities=[Instrumentation(settings=InstrumentationSettings(include_message_history=False))],
    )

    @agent.tool_plain
    def get_answer() -> int:
        return 42

    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('Earlier')]),
        ModelResponse(parts=[TextPart('Earlier answer')]),
    ]
    await agent.run('Hello', message_history=history)

    spans = capfire.exporter.exported_spans_as_dict(parse_json_attributes=True)
    inputs = [span['attributes']['gen_ai.input.messages'] for span in spans if span['name'].startswith('chat ')]
    assert inputs == snapshot(
        [
            [{'role': 'user', 'parts': [{'type': 'text', 'content': 'Hello'}]}],
            [
                {
                    'role': 'user',
                    'parts': [{'type': 'tool_call_response', 'id': 'call_1', 'name': 'get_answer', 'result': 42}],
                }
            ],
        ]
    )
    run_span = next(span for span in spans if span['name'] == 'invoke_agent agent')
    assert len(run_span['attributes']['pydantic_ai.all_messages']) == 6
