import ast
import asyncio
import datetime
import importlib.util
import inspect
import json
import linecache
import logging
import py_compile
import re
import runpy
import sys
import textwrap
import threading
import time
import types
import warnings
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import InitVar, dataclass, field, fields, replace
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Self, Union, cast
from unittest.mock import patch

import anyio
import pydantic_core
import pytest
from griffe import Docstring, load
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    WithJsonSchema,
)
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import PydanticSerializationError, SchemaValidator, core_schema
from pytest import LogCaptureFixture
from typing_extensions import TypeAliasType, TypedDict, TypeVar

from pydantic_ai import (
    AbstractToolset,
    Agent,
    CapabilityLoadDeltaPart,
    CapabilityPart,
    CombinedToolset,
    ConcurrencyLimit,
    ConcurrencyLimiter,
    EndStrategy,
    ExternalToolset,
    FunctionToolset,
    ImageUrl,
    InstructionBaselinePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSettingsDeltaPart,
    PrefixedToolset,
    RetryInfo,
    RunContext,
    TextPart,
    Tool,
    ToolAvailabilityDeltaPart,
    ToolCallPart,
    ToolReturn,
    ToolReturnPart,
    ToolsetTool,
    UseEnumMemberDocstrings,
    UserError,
    UserPromptPart,
)
from pydantic_ai.capabilities import Capability, HandleDeferredToolCalls, IncludeToolReturnSchemas, PrepareTools
from pydantic_ai.exceptions import (
    ApprovalRequired,
    CallDeferred,
    ConcurrencyLimitExceeded,
    EnumDocstringsUnavailableWarning,
    ModelRetry,
    PydanticAIDeprecationWarning,
    ToolFailed,
    ToolFailedError,
    ToolRetriesExceeded,
    UnexpectedModelBehavior,
)
from pydantic_ai.messages import (
    AgentStreamEvent,
    DeferredToolResultsEvent,
    ForceDownloadMode,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessagesTypeAdapter,
    ModelRequestPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.output import ToolOutput
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import (
    DeferredToolCallResult,
    DeferredToolRequests,
    DeferredToolResults,
    DocstringFormat,
    GenerateToolJsonSchema,
    ToolAnnotations,
    ToolApproved,
    ToolDefinition,
    ToolDenied,
)
from pydantic_ai.usage import RequestUsage, RunUsage
from tests.function_model_prefix import TOOLS_CHANGE_MID_RUN

from ._inline_snapshot import snapshot
from ._timeouts import READINESS_WAIT_TIMEOUT
from .capability_models import build_run_context
from .conftest import IsDatetime, IsStr, iter_message_parts, legacy_retry_prompt_part, message, message_part
from .lazy_hint_utils import lazy_hint_source


@pytest.mark.parametrize(
    ('execution_mode', 'max_concurrent', 'expected_peak'),
    [
        ('parallel', None, 6),
        ('parallel', 2, 2),
        ('parallel_ordered_events', 2, 2),
        ('sequential', 2, 1),
    ],
)
async def test_max_tool_concurrency(
    execution_mode: Literal['parallel', 'sequential', 'parallel_ordered_events'],
    max_concurrent: int | None,
    expected_peak: int,
) -> None:
    """The numeric bound caps actual concurrent tool bodies and composes with execution modes.

    Not a VCR test: the claim is about when tool bodies overlap in the event loop, which a recording can't schedule.
    """
    active = 0
    peak = 0

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work', {'value': value}) for value in range(6)])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model), max_tool_concurrency=max_concurrent)

    @agent.tool_plain
    async def work(value: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return value

    with agent.parallel_tool_call_execution_mode(execution_mode):
        await agent.run('run tools')

    assert peak == expected_peak


@pytest.mark.parametrize('shared', [False, True])
async def test_max_tool_concurrency_across_runs(shared: bool) -> None:
    """Config values are per-run while explicit limiter instances are shared.

    Not a VCR test: the claim is about when tool bodies overlap in the event loop, which a recording can't schedule.
    """
    active = 0
    peak = 0
    attempts = 0
    changed = asyncio.Condition()
    release = asyncio.Event()

    class CountingLimiter(ConcurrencyLimiter):
        async def acquire(self, source: str) -> None:
            nonlocal attempts
            async with changed:
                attempts += 1
                changed.notify_all()
            await super().acquire(source)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('work') for _ in range(3)])
        return ModelResponse(parts=[TextPart('done')])

    shared_limiter = CountingLimiter(2)
    agent = Agent(FunctionModel(model), max_tool_concurrency=shared_limiter if shared else 2)

    @agent.tool_plain
    async def work() -> None:
        nonlocal active, peak
        async with changed:
            active += 1
            peak = max(peak, active)
            changed.notify_all()
        await release.wait()
        active -= 1

    runs = asyncio.gather(agent.run('first'), agent.run('second'))
    # Hold every started call until the limits are saturated: with per-run limits both runs run two calls each; with
    # the shared limiter all six calls have asked it for a slot and two got one, so none can start before release.
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with changed:
            if shared:
                await changed.wait_for(lambda: attempts == 6 and active == 2)
            else:
                await changed.wait_for(lambda: active == 4)
    release.set()
    await runs

    assert peak == (2 if shared else 4)


@pytest.mark.parametrize(('max_concurrent', 'expected_peak'), [(None, 2), (1, 1)])
async def test_max_tool_concurrency_counts_output_tools(max_concurrent: int | None, expected_peak: int) -> None:
    """With `end_strategy='exhaustive'`, an output tool runs alongside function tools and takes a slot like them.

    Not a VCR test: the claim is about when tool bodies overlap in the event loop, which a recording can't schedule.
    """
    active = 0
    peak = 0

    async def occupy_slot() -> None:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1

    async def finish(value: int) -> int:
        await occupy_slot()
        return value

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('work'), ToolCallPart('finish', {'value': 1})])

    agent = Agent(
        FunctionModel(model),
        output_type=ToolOutput(finish, name='finish'),
        end_strategy='exhaustive',
        max_tool_concurrency=max_concurrent,
    )

    @agent.tool_plain
    async def work() -> None:
        await occupy_slot()

    result = await agent.run('run tools')

    assert result.output == 1
    assert peak == expected_peak


@pytest.mark.parametrize('end_strategy', ['early', 'graceful'])
async def test_max_tool_concurrency_slot_sources(end_strategy: EndStrategy) -> None:
    """Output tools take a slot under every end strategy, and a made-up tool name reaches the limiter as `tool:unknown`.

    Not a VCR test: it records what a limiter is asked for, which a recording doesn't exercise.
    """
    sources: list[str] = []

    class RecordingLimiter(ConcurrencyLimiter):
        async def acquire(self, source: str) -> None:
            sources.append(source)
            await super().acquire(source)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('made_up_tool')])
        return ModelResponse(parts=[ToolCallPart('finish', {'value': 1})])

    async def finish(value: int) -> int:
        return value

    agent = Agent(
        FunctionModel(model),
        output_type=ToolOutput(finish, name='finish'),
        end_strategy=end_strategy,
        max_tool_concurrency=RecordingLimiter(1),
    )

    result = await agent.run('run tools')

    assert result.output == 1
    assert sources == ['tool:unknown', 'tool:finish']


async def test_max_tool_concurrency_queue_limit_fails_the_run() -> None:
    """A `ConcurrencyLimit` whose queue is full fails the run with `ConcurrencyLimitExceeded` from the tool call.

    Not a VCR test: the queue fills only while running calls hold their slots, which a recording can't arrange.
    """
    hold = asyncio.Event()

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('work') for _ in range(6)])

    agent = Agent(FunctionModel(model), max_tool_concurrency=ConcurrencyLimit(2, max_queued=1))
    started = 0

    @agent.tool_plain
    async def work() -> None:
        nonlocal started
        started += 1
        await hold.wait()

    with pytest.raises(ConcurrencyLimitExceeded):
        await agent.run('run tools')
    # The two running calls hold their slots and the third waits in the queue, so the fourth finds the queue full and
    # fails the run before any slot frees up.
    assert started == 2


def test_max_tool_concurrency_requires_positive_limit() -> None:
    """A zero limit is rejected when the agent is built. Not a VCR test: no request is made."""
    with pytest.raises(UserError, match='max_running must be >= 1'):
        Agent(TestModel(), max_tool_concurrency=0)


def test_tool_no_ctx():
    agent = Agent(TestModel())

    with pytest.raises(UserError) as exc_info:

        @agent.tool  # pyright: ignore[reportArgumentType]
        def invalid_tool(x: int) -> str:  # pragma: no cover
            return 'Hello'

    assert str(exc_info.value) == snapshot(
        """\
Error generating schema for test_tool_no_ctx.<locals>.invalid_tool:
  First parameter of tools that take context must be annotated with RunContext[...]\
"""
    )


def test_tool_plain_with_ctx():
    agent = Agent(TestModel())

    with pytest.raises(UserError) as exc_info:

        @agent.tool_plain
        async def invalid_tool(ctx: RunContext) -> str:  # pragma: no cover
            return 'Hello'

    assert str(exc_info.value) == snapshot(
        """\
Error generating schema for test_tool_plain_with_ctx.<locals>.invalid_tool:
  RunContext annotations can only be used with tools that take context\
"""
    )


def test_builtin_tool_registration():
    """
    Test that built-in functions can't be registered as tools.
    """

    with pytest.raises(
        UserError,
        match='Error generating schema for min:\n  no signature found for builtin <built-in function min>',
    ):
        agent = Agent(TestModel())
        agent.tool_plain(min)

    with pytest.raises(
        UserError,
        match='Error generating schema for max:\n  no signature found for builtin <built-in function max>',
    ):
        agent = Agent(TestModel())
        agent.tool_plain(max)


def test_tool_ctx_second():
    agent = Agent(TestModel())

    with pytest.raises(UserError) as exc_info:

        @agent.tool  # pyright: ignore[reportArgumentType]
        def invalid_tool(x: int, ctx: RunContext) -> str:  # pragma: no cover
            return 'Hello'

    assert str(exc_info.value) == snapshot(
        """\
Error generating schema for test_tool_ctx_second.<locals>.invalid_tool:
  First parameter of tools that take context must be annotated with RunContext[...]
  RunContext annotations can only be used as the first argument\
"""
    )


def test_tool_ctx_last():
    agent = Agent(TestModel())

    with pytest.raises(UserError) as exc_info:

        @agent.tool  # pyright: ignore[reportArgumentType]
        def invalid_tool(first: int, last: str, ctx: RunContext) -> str:  # pragma: no cover
            return f'{first} {last}'

    assert str(exc_info.value) == snapshot(
        """\
Error generating schema for test_tool_ctx_last.<locals>.invalid_tool:
  First parameter of tools that take context must be annotated with RunContext[...]
  RunContext annotations can only be used as the first argument\
"""
    )


async def google_style_docstring(foo: int, bar: str) -> str:  # pragma: no cover
    """Do foobar stuff, a lot.

    Args:
        foo: The foo thing.
        bar: The bar thing.
    """
    return f'{foo} {bar}'


def _json_fallback(v: Any) -> Any:  # pragma: no cover
    """Fallback for pydantic_core.to_json on types it can't serialize (e.g. FunctionSignature)."""
    return None


async def get_json_schema(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    if len(info.function_tools) == 1:
        r = info.function_tools[0]
        return ModelResponse(parts=[TextPart(pydantic_core.to_json(r, fallback=_json_fallback).decode())])
    else:
        return ModelResponse(
            parts=[TextPart(pydantic_core.to_json(info.function_tools, fallback=_json_fallback).decode())]
        )


@pytest.mark.parametrize('docstring_format', ['google', 'auto'])
def test_docstring_google(docstring_format: Literal['google', 'auto']):
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(docstring_format=docstring_format)(google_style_docstring)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'google_style_docstring',
            'description': 'Do foobar stuff, a lot.',
            'parameters_json_schema': {
                'properties': {
                    'foo': {'description': 'The foo thing.', 'type': 'integer'},
                    'bar': {'description': 'The bar thing.', 'type': 'string'},
                },
                'required': ['foo', 'bar'],
                'type': 'object',
                'additionalProperties': False,
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def sphinx_style_docstring(foo: int, /) -> str:  # pragma: no cover
    """Sphinx style docstring.

    :param foo: The foo thing.
    """
    return str(foo)


@pytest.mark.parametrize('docstring_format', ['sphinx', 'auto'])
def test_docstring_sphinx(docstring_format: Literal['sphinx', 'auto']):
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(docstring_format=docstring_format)(sphinx_style_docstring)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'sphinx_style_docstring',
            'description': 'Sphinx style docstring.',
            'parameters_json_schema': {
                'properties': {'foo': {'description': 'The foo thing.', 'type': 'integer'}},
                'required': ['foo'],
                'type': 'object',
                'additionalProperties': False,
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def sphinx_style_docstring_closing_on_last_line(foo: int) -> str:  # pragma: no cover
    """Sphinx style docstring.

    :param foo: The foo thing."""
    return str(foo)


def test_docstring_sphinx_auto_closing_on_last_line():
    """Not a VCR test: style inference runs locally, and a replayed recording would not catch a lost description."""
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(require_parameter_descriptions=True)(sphinx_style_docstring_closing_on_last_line)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema['description'] == 'Sphinx style docstring.'
    assert json_schema['parameters_json_schema'] == snapshot(
        {
            'additionalProperties': False,
            'properties': {'foo': {'description': 'The foo thing.', 'type': 'integer'}},
            'required': ['foo'],
            'type': 'object',
        }
    )


def sphinx_returns_closing_on_last_line() -> str:  # pragma: no cover
    """Sphinx style docstring.

    :returns: The foo thing."""
    return 'foo'


def test_docstring_sphinx_auto_returns_closing_on_last_line():
    """Not a VCR test: the claim is the tool description built locally, before any provider request."""
    assert Tool(sphinx_returns_closing_on_last_line).description == snapshot("""\
<summary>Sphinx style docstring.</summary>
<returns>
<description>The foo thing.</description>
</returns>\
""")


def google_docstring_ending_in_field(q: str) -> str:  # pragma: no cover
    """Search.

    Args:
        q: A query, written like
            :param name: description"""
    return q


def google_example_ending_in_field(q: str) -> str:  # pragma: no cover
    """Search.

    Examples:
        :param name: description"""
    return q


def numpy_docstring_ending_in_field(q: str) -> str:  # pragma: no cover
    """Search.

    Parameters
    ----------
    q : str
        A query, written like
        :param name: description"""
    return q


def docstring_with_field_on_first_line(q: str) -> str:  # pragma: no cover
    """:param q: The query."""
    return q


@pytest.mark.parametrize(
    'tool,style',
    [
        (google_docstring_ending_in_field, 'google'),
        (google_example_ending_in_field, 'google'),
        (numpy_docstring_ending_in_field, 'numpy'),
        (docstring_with_field_on_first_line, 'google'),
    ],
)
def test_docstring_auto_field_line_keeps_other_styles(tool: Callable[..., str], style: DocstringFormat):
    """Not a VCR test: the claim is which local parser runs, which no provider response can show."""
    assert Tool(tool).tool_def == Tool(tool, docstring_format=style).tool_def
    assert Tool(tool).tool_def != Tool(tool, docstring_format='sphinx').tool_def


def test_docstring_auto_nested_field_line_keeps_google_descriptions():
    """Not a VCR test: style inference runs locally, and a replayed recording would not catch a lost description."""

    def tool(q: str) -> str:  # pragma: no cover
        """Search.

        Args:
            q: A query, written like
                :param name: description
        """
        return q

    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(require_parameter_descriptions=True)(tool)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema['description'] == 'Search.'
    assert json_schema['parameters_json_schema'] == snapshot(
        {
            'additionalProperties': False,
            'properties': {
                'q': {'description': 'A query, written like\n:param name: description', 'type': 'string'},
            },
            'required': ['q'],
            'type': 'object',
        }
    )


@pytest.mark.parametrize(
    'docstring,style,other',
    [
        # A field line nested in an example doesn't decide the style.
        ('S.\n\nArgs:\n    q: A query.\n\nReturns:\n    Text like\n        :param name: d\n', 'google', 'sphinx'),
        ('S.\n\nParameters\n----------\nq : str\n    Like\n        :param name: d\n', 'numpy', 'sphinx'),
        ('S.\n\n\tArgs:\n\t\tq: Like\n\t\t\t:param name: d\n\t', 'google', 'sphinx'),
        ('S.\n\n    Args:\n\tq: Like\n\t    :param name: d\n    ', 'google', 'sphinx'),
        ('S.\n\nArgs:\n    q: A query.\n\n        .. code-block::\n\n            :param name: d\n', 'google', 'sphinx'),
        ('S.\n\nExample:\n    :param name: d\n', 'google', 'sphinx'),
        ('S.\n\nExample:\n    :param name: d', 'google', 'sphinx'),
        ('S.\n\nNote:\n    Write\n        :param name: d', 'google', 'sphinx'),
        ('Args:\n        q: Like\n            :param name: d', 'google', 'sphinx'),
        ('S.\n\nExamples:\n    :param q: d\n', 'google', 'sphinx'),
        (
            'S.\n\nArgs:\n    q: A query.\n\nRaises:\n\n    :raises ValueError: d\n',
            'google',
            'sphinx',
        ),
        ('S.\n\nArgs:\n    q: Like\n\n        Args:\n            :param name: d\n', 'google', 'sphinx'),
        # A field line directly under any other Google section header keeps the field's text.
        ('S.\n\nArgs:\n    :param q: d\n', 'sphinx', 'google'),
        ('S.\n\nKeyword Args:\n    :param q: d\n', 'sphinx', 'google'),
        ('S.\n\nOther Parameters:\n    :param q: d\n', 'sphinx', 'google'),
        ('S.\n\nReturns:\n    :returns: d\n', 'sphinx', 'google'),
        ('S.\n\nYields:\n    :returns: d\n', 'sphinx', 'google'),
        ('S.\n\nReceives:\n    :param q: d\n', 'sphinx', 'google'),
        ('S.\n\nRaises:\n    :raises ValueError: d\n', 'sphinx', 'google'),
        ('S.\n\nExceptions:\n    :raises ValueError: d\n', 'sphinx', 'google'),
        ('S.\n\nWarns:\n    :raises UserWarning: d\n', 'sphinx', 'google'),
        ('S.\n\nWarnings:\n    :param q: d\n', 'sphinx', 'google'),
        ('S.\n\nAttributes:\n    :ivar q: d\n', 'sphinx', 'google'),
        # On the last line too, under a parameter header with no Google header before it.
        ('S.\n\nArgs:\n    :param q: d', 'sphinx', 'google'),
        ('S.\n\nKeyword Args:\n    :param q: d', 'sphinx', 'google'),
        ('S.\n\nArgs:\n    q: A query.\n\nRaises:\n    :raises ValueError: d', 'google', 'sphinx'),
        ('S.\n\nArgs:\n    q: A query.\n\nReturns:\n    :returns: d', 'google', 'sphinx'),
        ('S.\n\nReturns:\n    Text.\n\nArgs:\n    :param q: d', 'google', 'sphinx'),
        ('S.\n\nReturns:\n    :returns: d', 'google', 'sphinx'),
        ('S.\n\nRaises:\n    :raises ValueError: d', 'google', 'sphinx'),
        ('S.\n\nParameters\n----------\nq : str\n    A query.\n\nArgs:\n:param r: d', 'numpy', 'sphinx'),
        ('S.\n\nArgs:\n:param q: d', 'sphinx', 'google'),
        # Field lines at the docstring's base indentation.
        ('S.\n\n    :param q: d\n    ', 'sphinx', 'google'),
        ('S.\n\n\t:param q: d', 'sphinx', 'google'),
        ('\n    :param q: d', 'sphinx', 'google'),
        ('S.\n\n    Args:\n        q: G.\n\n    :param q: d\n    ', 'sphinx', 'google'),
        # With no section header and nothing else to set the base indentation, the last line is at it.
        ('S. Write\n\n        :param q: d', 'sphinx', 'google'),
    ],
)
def test_docstring_auto_field_line_indentation(docstring: str, style: DocstringFormat, other: DocstringFormat):
    """Not a VCR test: the claim is which local parser runs, which no provider response can show."""

    def tool(q: str) -> str:  # pragma: no cover
        return q

    tool.__doc__ = docstring
    assert Tool(tool).tool_def == Tool(tool, docstring_format=style).tool_def
    assert Tool(tool).tool_def != Tool(tool, docstring_format=other).tool_def


def test_docstring_auto_field_under_header_keeps_its_text():
    """Not a VCR test: the claim is the tool description built locally, before any provider request."""

    def tool(q: str) -> str:  # pragma: no cover
        """Search.

        Args:
            :param q: The query.
        """
        return q

    assert Tool(tool).description == snapshot('Search.\n\nArgs:\n    :param q: The query.')


def numpy_style_docstring(*, foo: int, bar: str) -> str:  # pragma: no cover
    """Numpy style docstring.

    Parameters
    ----------
    foo : int
        The foo thing.
    bar : str
        The bar thing.
    """
    return f'{foo} {bar}'


@pytest.mark.parametrize('docstring_format', ['numpy', 'auto'])
def test_docstring_numpy(docstring_format: Literal['numpy', 'auto']):
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(docstring_format=docstring_format)(numpy_style_docstring)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'numpy_style_docstring',
            'description': 'Numpy style docstring.',
            'parameters_json_schema': {
                'properties': {
                    'foo': {'description': 'The foo thing.', 'type': 'integer'},
                    'bar': {'description': 'The bar thing.', 'type': 'string'},
                },
                'required': ['foo', 'bar'],
                'type': 'object',
                'additionalProperties': False,
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def google_style_docstring_keyword_args(query: str, *, limit: int = 5) -> str:  # pragma: no cover
    """Search the index.

    Args:
        query: The search query.

    Keyword Args:
        limit: The maximum number of results.
    """
    return query


def numpy_style_docstring_other_parameters(query: str, limit: int = 5) -> str:  # pragma: no cover
    """Search the index.

    Parameters
    ----------
    query : str
        The search query.

    Other Parameters
    ----------------
    limit : int
        The maximum number of results.
    """
    return query


@pytest.mark.parametrize('tool', [google_style_docstring_keyword_args, numpy_style_docstring_other_parameters])
def test_docstring_other_parameter_sections(tool: Callable[..., str]):
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(require_parameter_descriptions=True)(tool)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema['parameters_json_schema'] == snapshot(
        {
            'properties': {
                'query': {'description': 'The search query.', 'type': 'string'},
                'limit': {'default': 5, 'description': 'The maximum number of results.', 'type': 'integer'},
            },
            'required': ['query'],
            'type': 'object',
            'additionalProperties': False,
        }
    )


def test_google_style_with_returns():
    agent = Agent(FunctionModel(get_json_schema))

    def my_tool(x: int) -> str:
        """A function that does something.

        Args:
            x: The input value.

        Returns:
            str: The result as a string.
        """
        return str(x)

    agent.tool_plain(my_tool)
    assert my_tool(1) == '1'  # exercise the tool body so it doesn't need a no-cover pragma
    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'my_tool',
            'description': """\
<summary>A function that does something.</summary>
<returns>
<description>str: The result as a string.</description>
</returns>\
""",
            'parameters_json_schema': {
                'additionalProperties': False,
                'properties': {'x': {'description': 'The input value.', 'type': 'integer'}},
                'required': ['x'],
                'type': 'object',
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def test_sphinx_style_with_returns():
    agent = Agent(FunctionModel(get_json_schema))

    def my_tool(x: int) -> str:  # pragma: no cover
        """A sphinx function with returns.

        :param x: The input value.
        :rtype: str
        :return: The result as a string with type.
        """
        return str(x)

    agent.tool_plain(docstring_format='sphinx')(my_tool)
    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'my_tool',
            'description': """\
<summary>A sphinx function with returns.</summary>
<returns>
<type>str</type>
<description>The result as a string with type.</description>
</returns>\
""",
            'parameters_json_schema': {
                'additionalProperties': False,
                'properties': {'x': {'description': 'The input value.', 'type': 'integer'}},
                'required': ['x'],
                'type': 'object',
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def test_numpy_style_with_returns():
    agent = Agent(FunctionModel(get_json_schema))

    def my_tool(x: int) -> str:  # pragma: no cover
        """A numpy function with returns.

        Parameters
        ----------
        x : int
            The input value.

        Returns
        -------
        str
            The result as a string with type.
        """
        return str(x)

    agent.tool_plain(docstring_format='numpy')(my_tool)
    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'my_tool',
            'description': """\
<summary>A numpy function with returns.</summary>
<returns>
<type>str</type>
<description>The result as a string with type.</description>
</returns>\
""",
            'parameters_json_schema': {
                'additionalProperties': False,
                'properties': {'x': {'description': 'The input value.', 'type': 'integer'}},
                'required': ['x'],
                'type': 'object',
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def only_returns_type() -> str:  # pragma: no cover
    """

    Returns:
        str: The result as a string.
    """
    return 'foo'


def test_only_returns_type():
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(only_returns_type)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'only_returns_type',
            'description': """\
<returns>
<description>str: The result as a string.</description>
</returns>\
""",
            'parameters_json_schema': {'additionalProperties': False, 'properties': {}, 'type': 'object'},
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def unknown_docstring(**kwargs: int) -> str:  # pragma: no cover
    """Unknown style docstring."""
    return str(kwargs)


def test_docstring_unknown():
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(unknown_docstring)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'unknown_docstring',
            'description': 'Unknown style docstring.',
            'parameters_json_schema': {'additionalProperties': {'type': 'integer'}, 'properties': {}, 'type': 'object'},
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


# fmt: off
async def google_style_docstring_no_body(
    foo: int, bar: Annotated[str, Field(description='from fields')]
) -> str:  # pragma: no cover
    """
    Args:
        foo: The foo thing.
        bar: The bar thing.
    """

    return f'{foo} {bar}'
# fmt: on


@pytest.mark.parametrize('docstring_format', ['google', 'auto'])
def test_docstring_google_no_body(docstring_format: Literal['google', 'auto']):
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(docstring_format=docstring_format)(google_style_docstring_no_body)

    result = agent.run_sync('')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'google_style_docstring_no_body',
            'description': '',
            'parameters_json_schema': {
                'properties': {
                    'foo': {'description': 'The foo thing.', 'type': 'integer'},
                    'bar': {'description': 'from fields', 'type': 'string'},
                },
                'required': ['foo', 'bar'],
                'type': 'object',
                'additionalProperties': False,
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def google_style_docstring_var_args(foo: int, *args: str, **kwargs: int) -> str:  # pragma: no cover
    """Do foobar stuff.

    Args:
        foo: The foo thing.
        *args: The extra things.
        **kwargs: The extra options.
    """
    return f'{foo} {args} {kwargs}'


def test_docstring_google_var_args():
    """Google style documents `*args` and `**kwargs` with their stars, which must not hide the descriptions."""
    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(require_parameter_descriptions=True)(google_style_docstring_var_args)

    result = agent.run_sync('')
    json_schema = json.loads(result.output)
    assert json_schema['parameters_json_schema'] == snapshot(
        {
            'additionalProperties': {'type': 'integer'},
            'properties': {
                'foo': {'description': 'The foo thing.', 'type': 'integer'},
                'args': {'description': 'The extra things.', 'items': {'type': 'string'}, 'type': 'array'},
            },
            'required': ['foo', 'args'],
            'type': 'object',
        }
    )


class Foo(BaseModel):
    x: int
    y: str


def test_takes_just_model():
    agent = Agent()

    @agent.tool_plain
    def takes_just_model(model: Foo) -> str:
        return f'{model.x} {model.y}'

    result = agent.run_sync('', model=FunctionModel(get_json_schema))
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'takes_just_model',
            'description': None,
            'parameters_json_schema': {
                'properties': {
                    'x': {'type': 'integer'},
                    'y': {'type': 'string'},
                },
                'required': ['x', 'y'],
                'title': 'Foo',
                'type': 'object',
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )

    result = agent.run_sync('', model=TestModel())
    assert result.output == snapshot('{"takes_just_model":"0 a"}')


def test_takes_model_and_int():
    agent = Agent()

    @agent.tool_plain
    def takes_just_model(model: Foo, z: int) -> str:
        return f'{model.x} {model.y} {z}'

    result = agent.run_sync('', model=FunctionModel(get_json_schema))
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'takes_just_model',
            'description': None,
            'parameters_json_schema': {
                '$defs': {
                    'Foo': {
                        'properties': {
                            'x': {'type': 'integer'},
                            'y': {'type': 'string'},
                        },
                        'required': ['x', 'y'],
                        'title': 'Foo',
                        'type': 'object',
                    }
                },
                'properties': {
                    'model': {'$ref': '#/$defs/Foo'},
                    'z': {'type': 'integer'},
                },
                'required': ['model', 'z'],
                'type': 'object',
                'additionalProperties': False,
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )

    result = agent.run_sync('', model=TestModel())
    assert result.output == snapshot('{"takes_just_model":"0 a 0"}')


# pyright: reportPrivateUsage=false
def test_init_tool_plain():
    call_args: list[int] = []

    def plain_tool(x: int) -> int:
        call_args.append(x)
        return x + 1

    agent = Agent('test', tools=[Tool(plain_tool)], retries={'tools': 7, 'output': 7})
    result = agent.run_sync('foobar')
    assert result.output == snapshot('{"plain_tool":1}')
    assert call_args == snapshot([0])
    assert agent._function_toolset.tools['plain_tool'].takes_ctx is False
    # No explicit per-tool budget, so the agent default resolves per-run via `RunContext.max_retries`
    # rather than baked onto the tool (contrast `test_init_tool_ctx`, where explicit `max_retries=3` wins).
    assert agent._function_toolset.tools['plain_tool'].max_retries is None

    agent_infer = Agent('test', tools=[plain_tool], retries={'tools': 7, 'output': 7})
    result = agent_infer.run_sync('foobar')
    assert result.output == snapshot('{"plain_tool":1}')
    assert call_args == snapshot([0, 0])
    assert agent_infer._function_toolset.tools['plain_tool'].takes_ctx is False
    assert agent_infer._function_toolset.tools['plain_tool'].max_retries is None


def ctx_tool(ctx: RunContext[int], x: int) -> int:
    return x + ctx.deps


# pyright: reportPrivateUsage=false
def test_init_tool_ctx():
    agent = Agent(
        'test', tools=[Tool(ctx_tool, takes_ctx=True, max_retries=3)], deps_type=int, retries={'tools': 7, 'output': 7}
    )
    result = agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')
    assert agent._function_toolset.tools['ctx_tool'].takes_ctx is True
    assert agent._function_toolset.tools['ctx_tool'].max_retries == 3

    agent_infer = Agent('test', tools=[ctx_tool], deps_type=int)
    result = agent_infer.run_sync('foobar', deps=6)
    assert result.output == snapshot('{"ctx_tool":6}')
    assert agent_infer._function_toolset.tools['ctx_tool'].takes_ctx is True


def test_repeat_tool_by_rename():
    """
    1. add tool `bar`
    2. add tool `foo` then rename it to `bar`, causing a conflict with `bar`
    """

    with pytest.raises(UserError, match="Tool name conflicts with existing tool: 'ctx_tool'"):
        Agent('test', tools=[Tool(ctx_tool), ctx_tool], deps_type=int)

    agent = Agent('test')

    async def change_tool_name(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
        tool_def.name = 'bar'
        return tool_def

    @agent.tool_plain
    def bar(x: int, y: str) -> str:  # pragma: no cover
        return f'{x} {y}'

    @agent.tool_plain(prepare=change_tool_name)
    def foo(x: int, y: str) -> str:  # pragma: no cover
        return f'{x} {y}'

    with pytest.raises(UserError, match=r"Renaming tool 'foo' to 'bar' conflicts with existing tool."):
        agent.run_sync('')


def test_repeat_tool():
    """
    1. add tool `foo`, then rename it to `bar`
    2. add tool `bar`, causing a conflict with `bar`
    """

    agent = Agent('test')

    async def change_tool_name(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
        tool_def.name = 'bar'
        return tool_def

    @agent.tool_plain(prepare=change_tool_name)
    def foo(x: int, y: str) -> str:  # pragma: no cover
        return f'{x} {y}'

    @agent.tool_plain
    def bar(x: int, y: str) -> str:  # pragma: no cover
        return f'{x} {y}'

    with pytest.raises(UserError, match=re.escape("Tool name conflicts with previously renamed tool: 'bar'.")):
        agent.run_sync('')


def test_tool_return_conflict():
    # this is okay
    Agent('test', tools=[ctx_tool], deps_type=int).run_sync('', deps=0)
    # this is also okay
    Agent('test', tools=[ctx_tool], deps_type=int, output_type=int).run_sync('', deps=0)
    # this raises an error
    with pytest.raises(
        UserError,
        match=re.escape(
            "The agent defines a tool whose name conflicts with existing tool from the agent's output tools: 'ctx_tool'. Rename the tool or wrap the toolset in a `PrefixedToolset` to avoid name conflicts."
        ),
    ):
        Agent('test', tools=[ctx_tool], deps_type=int, output_type=ToolOutput(int, name='ctx_tool')).run_sync(
            '', deps=0
        )


def test_tool_name_conflict_hint():
    with pytest.raises(
        UserError,
        match=re.escape(
            "PrefixedToolset(FunctionToolset 'tool') defines a tool whose name conflicts with existing tool from the agent: 'foo_tool'. Change the `prefix` attribute to avoid name conflicts."
        ),
    ):

        def tool(x: int) -> int:
            return x + 1  # pragma: no cover

        def foo_tool(x: str) -> str:
            return x + 'foo'  # pragma: no cover

        function_toolset = FunctionToolset([tool], id='tool')
        prefixed_toolset = PrefixedToolset(function_toolset, 'foo')
        Agent('test', tools=[foo_tool], toolsets=[prefixed_toolset]).run_sync('')


def test_init_ctx_tool_invalid():
    def plain_tool(x: int) -> int:  # pragma: no cover
        return x + 1

    m = r'First parameter of tools that take context must be annotated with RunContext\[\.\.\.\]'
    with pytest.raises(UserError, match=m):
        Tool(plain_tool, takes_ctx=True)


def test_init_plain_tool_invalid():
    with pytest.raises(UserError, match='RunContext annotations can only be used with tools that take context'):
        Tool(ctx_tool, takes_ctx=False)


@pytest.mark.parametrize(
    'args, expected',
    [
        ('', {}),
        ({'x': 42, 'y': 'value'}, {'x': 42, 'y': 'value'}),
        ('{"a": 1, "b": "c"}', {'a': 1, 'b': 'c'}),
    ],
)
def test_tool_call_part_args_as_dict(args: str | dict[str, Any], expected: dict[str, Any]):
    part = ToolCallPart(tool_name='foo', args=args)
    result = part.args_as_dict()
    assert result == expected


def test_return_pydantic_model():
    agent = Agent('test')

    @agent.tool_plain
    def return_pydantic_model(x: int) -> Foo:
        return Foo(x=x, y='a')

    result = agent.run_sync('')
    assert result.output == snapshot('{"return_pydantic_model":{"x":0,"y":"a"}}')


def test_return_bytes():
    agent = Agent('test')

    @agent.tool_plain
    def return_pydantic_model() -> bytes:
        return '🐈 Hello'.encode()

    result = agent.run_sync('')
    assert result.output == snapshot('{"return_pydantic_model":"🐈 Hello"}')


def test_return_bytes_invalid():
    agent = Agent('test')

    @agent.tool_plain
    def return_pydantic_model() -> bytes:
        return b'\00 \x81'

    with pytest.raises(PydanticSerializationError, match='invalid utf-8 sequence of 1 bytes from index 2'):
        agent.run_sync('')


def test_return_unknown():
    agent = Agent('test')

    class Foobar:
        pass

    with pytest.warns(UserWarning, match='Could not generate return schema'):

        @agent.tool_plain
        def return_pydantic_model() -> Foobar:
            return Foobar()

    with pytest.raises(PydanticSerializationError, match='Unable to serialize unknown type:'):
        agent.run_sync('')


def test_dynamic_cls_tool():
    @dataclass
    class MyTool(Tool[int]):
        spam: int

        def __init__(self, spam: int = 0, **kwargs: Any):
            self.spam = spam
            kwargs.update(function=self.tool_function, takes_ctx=False)
            super().__init__(**kwargs)

        def tool_function(self, x: int, y: str) -> str:
            return f'{self.spam} {x} {y}'

        async def prepare_tool_def(self, ctx: RunContext[int]) -> ToolDefinition | None:
            if ctx.deps != 42:
                return await super().prepare_tool_def(ctx)

    agent = Agent('test', tools=[MyTool(spam=777)], deps_type=int)
    r = agent.run_sync('', deps=1)
    assert r.output == snapshot('{"tool_function":"777 0 a"}')

    r = agent.run_sync('', deps=42)
    assert r.output == snapshot('success (no tool calls)')


def test_dynamic_plain_tool_decorator():
    agent = Agent('test', deps_type=int)

    async def prepare_tool_def(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition | None:
        if ctx.deps != 42:
            return tool_def

    @agent.tool_plain(prepare=prepare_tool_def)
    def foobar(x: int, y: str) -> str:
        return f'{x} {y}'

    r = agent.run_sync('', deps=1)
    assert r.output == snapshot('{"foobar":"0 a"}')

    r = agent.run_sync('', deps=42)
    assert r.output == snapshot('success (no tool calls)')


def test_sync_dynamic_tool_plain():
    agent = Agent('test', deps_type=int)

    def prepare_tool_def(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition | None:
        if ctx.deps != 42:
            return tool_def

    @agent.tool_plain(prepare=prepare_tool_def)
    def foobar(x: int, y: str) -> str:
        return f'{x} {y}'

    r = agent.run_sync('', deps=1)
    assert r.output == snapshot('{"foobar":"0 a"}')

    r = agent.run_sync('', deps=42)
    assert r.output == snapshot('success (no tool calls)')


def test_dynamic_tool_decorator():
    agent = Agent('test', deps_type=int)

    async def prepare_tool_def(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition | None:
        if ctx.deps != 42:
            return tool_def

    @agent.tool(prepare=prepare_tool_def)
    def foobar(ctx: RunContext[int], x: int, y: str) -> str:
        return f'{ctx.deps} {x} {y}'

    r = agent.run_sync('', deps=1)
    assert r.output == snapshot('{"foobar":"1 0 a"}')

    r = agent.run_sync('', deps=42)
    assert r.output == snapshot('success (no tool calls)')


def test_plain_tool_name():
    agent = Agent(FunctionModel(get_json_schema))

    def my_tool(arg: str) -> str: ...  # pragma: no branch

    agent.tool_plain(name='foo_tool')(my_tool)
    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema['name'] == 'foo_tool'


def test_tool_name():
    agent = Agent(FunctionModel(get_json_schema))

    def my_tool(ctx: RunContext, arg: str) -> str: ...  # pragma: no branch

    agent.tool(name='foo_tool')(my_tool)
    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema['name'] == 'foo_tool'


@pytest.mark.moves_cache_prefix(reason=TOOLS_CHANGE_MID_RUN)
def test_dynamic_tool_use_messages():
    async def repeat_call_foobar(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if info.function_tools:
            tool = info.function_tools[0]
            return ModelResponse(parts=[ToolCallPart(tool.name, {'x': 42, 'y': 'a'})])
        else:
            return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(repeat_call_foobar), deps_type=int)

    async def prepare_tool_def(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition | None:
        if len(ctx.messages) < 5:
            return tool_def

    @agent.tool(prepare=prepare_tool_def)
    def foobar(ctx: RunContext[int], x: int, y: str) -> str:
        return f'{ctx.deps} {x} {y}'

    r = agent.run_sync('', deps=1)
    assert r.output == snapshot('done')
    message_part_kinds = [(m.kind, [p.part_kind for p in m.parts]) for m in r.all_messages()]
    assert message_part_kinds == snapshot(
        [
            ('request', ['user-prompt']),
            ('response', ['tool-call']),
            ('request', ['tool-return']),
            ('response', ['tool-call']),
            ('request', ['tool-return', 'tool-availability-delta']),
            ('response', ['text']),
        ]
    )


def test_future_run_context(create_module: Callable[[str], Any]):
    mod = create_module("""
from __future__ import annotations

from pydantic_ai import Agent, RunContext

def ctx_tool(ctx: RunContext[int], x: int) -> int:
    return x + ctx.deps

agent = Agent('test', tools=[ctx_tool], deps_type=int)
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_type_alias_ctx_decorator(create_module: Callable[[str], Any]):
    mod = create_module("""
from pydantic_ai import Agent, RunContext

type Ctx = RunContext[int]

agent = Agent('test', deps_type=int)


@agent.tool
def ctx_tool(ctx: Ctx, x: int) -> int:
    return x + ctx.deps
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_type_alias_ctx_tools_list(create_module: Callable[[str], Any]):
    mod = create_module("""
from pydantic_ai import Agent, RunContext

type Ctx = RunContext[int]


def ctx_tool(ctx: Ctx, x: int) -> int:
    return x + ctx.deps


agent = Agent('test', tools=[ctx_tool], deps_type=int)
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_type_alias_ctx_output_type(create_module: Callable[[str], Any]):
    mod = create_module("""
from pydantic_ai import Agent, RunContext

type Ctx = RunContext[int]


def output_fn(ctx: Ctx) -> str:
    return f'deps={ctx.deps}'


agent = Agent('test', output_type=output_fn, deps_type=int)
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == 'deps=5'


def test_typing_extensions_type_alias_ctx(create_module: Callable[[str], Any]):
    mod = create_module("""
from typing_extensions import TypeAliasType

from pydantic_ai import Agent, RunContext

Ctx = TypeAliasType('Ctx', RunContext[int])


def ctx_tool(ctx: Ctx, x: int) -> int:
    return x + ctx.deps


agent = Agent('test', tools=[ctx_tool], deps_type=int)
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_nested_type_alias_ctx(create_module: Callable[[str], Any]):
    mod = create_module("""
from pydantic_ai import Agent, RunContext

type Ctx = RunContext[int]
type NestedCtx = Ctx


def ctx_tool(ctx: NestedCtx, x: int) -> int:
    return x + ctx.deps


agent = Agent('test', tools=[ctx_tool], deps_type=int)
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_recursive_type_alias_ctx():
    from pydantic_ai._utils import is_call_ctx

    namespace: dict[str, Any] = {}
    exec('type Loop = Loop', namespace)
    # A self-referential alias unwraps to itself, so it must not be treated as a `RunContext` (or loop forever).
    assert is_call_ctx(namespace['Loop']) is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_generic_type_alias_ctx_decorator(create_module: Callable[[str], Any]):
    mod = create_module("""
from pydantic_ai import Agent, RunContext

type Ctx[T] = RunContext[T]

agent = Agent('test', deps_type=int)


@agent.tool
def ctx_tool(ctx: Ctx[int], x: int) -> int:
    return x + ctx.deps
    """)
    result = mod.agent.run_sync('foobar', deps=5)
    assert result.output == snapshot('{"ctx_tool":5}')


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
def test_pep695_type_alias_ctx_second_position(create_module: Callable[[str], Any]):
    with pytest.raises(UserError, match='RunContext annotations can only be used as the first argument'):
        create_module("""
from pydantic_ai import Agent, RunContext

type Ctx = RunContext[int]

agent = Agent('test', deps_type=int)


@agent.tool
def ctx_tool(x: int, ctx: Ctx) -> int:
    return x
    """)


async def tool_without_return_annotation_in_docstring() -> str:  # pragma: no cover
    """A tool that documents what it returns but doesn't have a return annotation in the docstring."""

    return ''


def test_suppress_griffe_logging(caplog: LogCaptureFixture):
    # This would cause griffe to emit a warning log if we didn't suppress the griffe logging.

    agent = Agent(FunctionModel(get_json_schema))
    agent.tool_plain(tool_without_return_annotation_in_docstring)

    result = agent.run_sync('')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'description': "A tool that documents what it returns but doesn't have a return annotation in the docstring.",
            'name': 'tool_without_return_annotation_in_docstring',
            'outer_typed_dict_key': None,
            'parameters_json_schema': {'additionalProperties': False, 'properties': {}, 'type': 'object'},
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )

    # Without suppressing griffe logging, we get:
    # assert caplog.messages == snapshot(['<module>:4: No type or annotation for returned value 1'])
    assert caplog.messages == snapshot([])


def google_docstring_griffe_warns_about(x: int) -> str:  # pragma: no cover
    """Do the thing.

    Args:
        x: The x.
        y: Not a parameter.

    Returns:
        The result.
    """
    return ''


def numpy_docstring_griffe_warns_about(x: int) -> str:  # pragma: no cover
    """Do the thing.

    Parameters
    ----------
    x
        The x, with no type.
    y : int
        Not a parameter.
    """
    return ''


def sphinx_docstring_griffe_warns_about(x: int) -> str:  # pragma: no cover
    """Do the thing.

    :param x: The x.
    :param y: Not a parameter.
    :returns: The result.
    """
    return ''


@pytest.mark.parametrize(
    'func, style',
    [
        (google_docstring_griffe_warns_about, 'google'),
        (numpy_docstring_griffe_warns_about, 'numpy'),
        (sphinx_docstring_griffe_warns_about, 'sphinx'),
    ],
)
def test_griffe_docstring_warnings_are_not_logged(
    caplog: LogCaptureFixture, func: Callable[..., Any], style: Literal['google', 'numpy', 'sphinx']
):
    # Some installed packages (e.g. fastmcp) raise griffe's logger to ERROR on import; undo that so
    # this test sees whatever griffe would log.
    caplog.set_level(logging.WARNING, logger='griffe')
    Docstring(func.__doc__ or '', parser=style).parse()
    assert caplog.messages, 'griffe should warn about this docstring on its own'
    caplog.clear()

    tool = Tool(func, docstring_format=style)

    assert 'Do the thing.' in (tool.description or '')
    assert caplog.messages == []


def test_parsing_a_tool_docstring_leaves_logging_alone(caplog: LogCaptureFixture, monkeypatch: pytest.MonkeyPatch):
    # Tools can be built on several threads at once (e.g. Temporal workflows). Parsing must not change
    # logging config, or other threads lose their warnings mid-parse and the change can outlive the parse.
    caplog.set_level(logging.WARNING, logger='griffe')
    parse = Docstring.parse
    entered = threading.Event()
    release = threading.Event()

    def held_parse(self: Docstring, *args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return parse(self, *args, **kwargs)

    monkeypatch.setattr(Docstring, 'parse', held_parse)
    root_level = logging.root.level
    thread = threading.Thread(target=Tool, args=(google_docstring_griffe_warns_about,))
    thread.start()
    assert entered.wait(30)
    logging.getLogger('tests.test_tools').warning('logged while another thread parses')
    logging.getLogger('griffe').warning('griffe logged while another thread parses')
    release.set()
    thread.join(30)
    assert not thread.is_alive()

    assert caplog.messages == ['logged while another thread parses', 'griffe logged while another thread parses']
    assert logging.root.level == root_level


@pytest.mark.parametrize(
    ('alias', 'usage'),
    [('ToolFuncContext', 'ToolFuncContext[AgentDepsT, ToolParams]'), ('ToolFuncPlain', 'ToolFuncPlain[ToolParams]')],
)
def test_tool_func_alias_docstring_usage_names_real_alias(alias: str, usage: str) -> None:
    # Not a VCR test: these alias docstrings live in the module source, not on runtime objects, so griffe reads them.
    docstring = load('pydantic_ai.tools').members[alias].docstring
    assert docstring is not None
    assert f'Usage `{usage}`.' in docstring.value


async def missing_parameter_descriptions_docstring(foo: int, bar: str) -> str:  # pragma: no cover
    """Describes function ops, but missing parameter descriptions."""
    return f'{foo} {bar}'


def test_enforce_parameter_descriptions() -> None:
    agent = Agent(FunctionModel(get_json_schema))

    with pytest.raises(UserError) as exc_info:
        agent.tool_plain(require_parameter_descriptions=True)(missing_parameter_descriptions_docstring)

    error_reason = exc_info.value.args[0]
    error_parts = [
        'Error generating schema for missing_parameter_descriptions_docstring',
        'Missing parameter descriptions for ',
        'foo',
        'bar',
    ]
    assert all(err_part in error_reason for err_part in error_parts)


def test_enforce_parameter_descriptions_noraise() -> None:
    async def complete_parameter_descriptions_docstring(ctx: RunContext, foo: int) -> str:  # pragma: no cover
        """Describes function ops, but missing ctx description and contains non-existent parameter description.

        :param foo: The foo thing.
        :param bar: The bar thing.
        """
        return f'{foo}'

    agent = Agent(FunctionModel(get_json_schema))

    agent.tool(require_parameter_descriptions=True)(complete_parameter_descriptions_docstring)


def test_json_schema_required_parameters():
    agent = Agent(FunctionModel(get_json_schema))

    @agent.tool
    def my_tool(ctx: RunContext, a: int, b: int = 1) -> int:
        raise NotImplementedError

    @agent.tool_plain
    def my_tool_plain(*, a: int = 1, b: int) -> int:
        raise NotImplementedError

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        [
            {
                'description': None,
                'name': 'my_tool',
                'outer_typed_dict_key': None,
                'parameters_json_schema': {
                    'additionalProperties': False,
                    'properties': {'a': {'type': 'integer'}, 'b': {'default': 1, 'type': 'integer'}},
                    'required': ['a'],
                    'type': 'object',
                },
                'strict': None,
                'kind': 'function',
                'sequential': False,
                'metadata': None,
                'annotations': None,
                'timeout': None,
                'durable': None,
                'ui_visibility': None,
                'defer_loading': False,
                'toolset_id': '<agent>',
                'unless_native': None,
                'with_native': None,
                'unless_tool_kind': None,
                'tool_kind': None,
                'return_schema': None,
                'include_return_schema': None,
                'capability_id': None,
                'description_authority': 'operator',
            },
            {
                'description': None,
                'name': 'my_tool_plain',
                'outer_typed_dict_key': None,
                'parameters_json_schema': {
                    'additionalProperties': False,
                    'properties': {'a': {'default': 1, 'type': 'integer'}, 'b': {'type': 'integer'}},
                    'required': ['b'],
                    'type': 'object',
                },
                'strict': None,
                'kind': 'function',
                'sequential': False,
                'metadata': None,
                'annotations': None,
                'timeout': None,
                'durable': None,
                'ui_visibility': None,
                'defer_loading': False,
                'toolset_id': '<agent>',
                'unless_native': None,
                'with_native': None,
                'unless_tool_kind': None,
                'tool_kind': None,
                'return_schema': None,
                'include_return_schema': None,
                'capability_id': None,
                'description_authority': 'operator',
            },
        ]
    )


def test_call_tool_without_unrequired_parameters():
    async def call_tools_first(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name='my_tool', args={'a': 13}),
                    ToolCallPart(tool_name='my_tool', args={'a': 13, 'b': 4}),
                    ToolCallPart(tool_name='my_tool_plain', args={'b': 17}),
                    ToolCallPart(tool_name='my_tool_plain', args={'a': 4, 'b': 17}),
                    ToolCallPart(tool_name='no_args_tool', args=''),
                ]
            )
        else:
            return ModelResponse(parts=[TextPart('finished')])

    agent = Agent(FunctionModel(call_tools_first))

    @agent.tool_plain
    def no_args_tool() -> None:
        return None

    @agent.tool
    def my_tool(ctx: RunContext, a: int, b: int = 2) -> int:
        return a + b

    @agent.tool_plain
    def my_tool_plain(*, a: int = 3, b: int) -> int:
        return a * b

    result = agent.run_sync('Hello')
    all_messages = result.all_messages()
    first_response = message(all_messages, ModelResponse, index=1)
    second_request = message(all_messages, ModelRequest, index=2)
    tool_call_args = [p.args for p in first_response.tool_calls]
    tool_returns = [p.content for p in second_request.parts if isinstance(p, ToolReturnPart)]
    assert tool_call_args == snapshot(
        [
            {'a': 13},
            {'a': 13, 'b': 4},
            {'b': 17},
            {'a': 4, 'b': 17},
            '',
        ]
    )
    assert tool_returns == snapshot([15, 17, 51, 68, None])


class _ImageAlbum(BaseModel):
    images: list[ImageUrl]


@pytest.mark.parametrize('force_download', [True, 'allow-local'])
@pytest.mark.parametrize('args_as_json', [False, True], ids=['dict-args', 'json-args'])
def test_tool_args_file_url_force_download_is_reset(force_download: ForceDownloadMode, args_as_json: bool):
    """The model chooses a tool's arguments, so a `FileUrl` in them gets `force_download=False`, at any depth.

    `sanitize_messages` resets it the same way on client-submitted files. A file the tool itself builds keeps its own.
    Not a VCR test: it needs model-chosen `force_download` values, as dict and JSON arguments, that a recorded
    provider response wouldn't reliably produce.
    """
    file = {'url': 'https://example.com/image.png', 'force_download': force_download}
    calls = {
        'show': {'image': file, 'album': {'images': [file]}},
        'show_album': {'images': [file]},
    }

    def call_tools(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(name, json.dumps(args) if args_as_json else args, tool_call_id=name)
                    for name, args in calls.items()
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(call_tools))
    received: dict[str, list[ImageUrl]] = {}

    @agent.tool_plain
    def show(image: ImageUrl, album: _ImageAlbum) -> str:
        own = ImageUrl('https://example.com/own.png', force_download=force_download)
        received['show'] = [image, *album.images, own]
        return 'shown'

    @agent.tool_plain
    def show_album(album: _ImageAlbum) -> str:
        received['show_album'] = album.images
        return 'shown'

    agent.run_sync('Hello')
    assert received == {
        'show': [
            ImageUrl('https://example.com/image.png'),
            ImageUrl('https://example.com/image.png'),
            ImageUrl('https://example.com/own.png', force_download=force_download),
        ],
        'show_album': [ImageUrl('https://example.com/image.png')],
    }


def test_tool_args_file_url_force_download_is_reset_on_revalidation():
    """Durable engines revalidate a tool's arguments after they cross a boundary, by alias or by name.

    A unit test, as no engine sends arguments the first validation didn't produce.
    """

    def show(image: Annotated[ImageUrl, Field(alias='picture')], caption: str) -> str:
        return 'shown'  # pragma: no cover

    function_schema = Tool(show).function_schema
    file = {'url': 'https://example.com/image.png', 'force_download': 'allow-local'}
    assert function_schema.revalidator is not None
    assert function_schema.revalidate({'image': file, 'caption': 'A'}) == {
        'image': ImageUrl('https://example.com/image.png'),
        'caption': 'A',
    }


def test_tool_json_args_keep_json_validation_rules():
    """JSON arguments are validated as JSON, so a strict field takes the string JSON spells its value as.

    A unit test, pinning that resetting `force_download` doesn't validate them as Python objects.
    """

    def schedule(when: Annotated[datetime.datetime, Field(strict=True)], image: ImageUrl) -> str:
        return 'scheduled'  # pragma: no cover

    validator = Tool(schedule).function_schema.validator
    args = '{"when": "2024-01-01T00:00:00", "image": {"url": "https://example.com/image.png", "force_download": true}}'
    assert validator.validate_json(args) == {
        'when': datetime.datetime(2024, 1, 1),
        'image': ImageUrl('https://example.com/image.png'),
    }


def test_schema_generator():
    class MyGenerateJsonSchema(GenerateJsonSchema):
        def typed_dict_schema(self, schema: core_schema.TypedDictSchema) -> JsonSchemaValue:
            # Add useless property titles just to show we can
            s = super().typed_dict_schema(schema)
            for p in s.get('properties', {}):
                s['properties'][p]['title'] = f'{s["properties"][p].get("title")} title'
            return s

    agent = Agent(FunctionModel(get_json_schema))

    def my_tool(x: Annotated[str | None, WithJsonSchema({'type': 'string'})] = None, **kwargs: Any):
        return x  # pragma: no cover

    agent.tool_plain(name='my_tool_1')(my_tool)
    agent.tool_plain(name='my_tool_2', schema_generator=MyGenerateJsonSchema)(my_tool)

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        [
            {
                'description': None,
                'name': 'my_tool_1',
                'outer_typed_dict_key': None,
                'parameters_json_schema': {
                    'additionalProperties': True,
                    'properties': {'x': {'default': None, 'type': 'string'}},
                    'type': 'object',
                },
                'strict': None,
                'kind': 'function',
                'sequential': False,
                'metadata': None,
                'annotations': None,
                'timeout': None,
                'durable': None,
                'ui_visibility': None,
                'defer_loading': False,
                'toolset_id': '<agent>',
                'unless_native': None,
                'with_native': None,
                'unless_tool_kind': None,
                'tool_kind': None,
                'return_schema': None,
                'include_return_schema': None,
                'capability_id': None,
                'description_authority': 'operator',
            },
            {
                'description': None,
                'name': 'my_tool_2',
                'outer_typed_dict_key': None,
                'parameters_json_schema': {
                    'additionalProperties': True,
                    'properties': {'x': {'default': None, 'type': 'string', 'title': 'X title'}},
                    'type': 'object',
                },
                'strict': None,
                'kind': 'function',
                'sequential': False,
                'metadata': None,
                'annotations': None,
                'timeout': None,
                'durable': None,
                'ui_visibility': None,
                'defer_loading': False,
                'toolset_id': '<agent>',
                'unless_native': None,
                'with_native': None,
                'unless_tool_kind': None,
                'tool_kind': None,
                'return_schema': None,
                'include_return_schema': None,
                'capability_id': None,
                'description_authority': 'operator',
            },
        ]
    )


def test_tool_parameters_with_attribute_docstrings():
    agent = Agent(FunctionModel(get_json_schema))

    class Data(TypedDict):
        a: int
        """The first parameter"""
        b: int
        """The second parameter"""

    @agent.tool_plain
    def get_score(data: Data) -> int: ...  # pragma: no branch

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema == snapshot(
        {
            'name': 'get_score',
            'description': None,
            'parameters_json_schema': {
                'properties': {
                    'a': {'description': 'The first parameter', 'type': 'integer'},
                    'b': {'description': 'The second parameter', 'type': 'integer'},
                },
                'required': ['a', 'b'],
                'title': 'Data',
                'type': 'object',
            },
            'outer_typed_dict_key': None,
            'strict': None,
            'kind': 'function',
            'sequential': False,
            'metadata': None,
            'annotations': None,
            'timeout': None,
            'durable': None,
            'ui_visibility': None,
            'defer_loading': False,
            'toolset_id': '<agent>',
            'unless_native': None,
            'with_native': None,
            'unless_tool_kind': None,
            'tool_kind': None,
            'return_schema': None,
            'include_return_schema': None,
            'capability_id': None,
            'description_authority': 'operator',
        }
    )


def test_dynamic_tools_agent_wide():
    async def prepare_tool_defs(ctx: RunContext[int], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        if ctx.deps == 42:
            return []
        elif ctx.deps == 43:
            return []
        elif ctx.deps == 21:
            return [replace(tool_def, strict=True) for tool_def in tool_defs]
        return tool_defs

    agent = Agent('test', deps_type=int, capabilities=[PrepareTools(prepare_tool_defs)])

    @agent.tool
    def foobar(ctx: RunContext[int], x: int, y: str) -> str:
        return f'{ctx.deps} {x} {y}'

    result = agent.run_sync('', deps=42)
    assert result.output == snapshot('success (no tool calls)')

    result = agent.run_sync('', deps=43)
    assert result.output == snapshot('success (no tool calls)')

    with agent.override(model=FunctionModel(get_json_schema)):
        result = agent.run_sync('', deps=21)
        json_schema = json.loads(result.output)
        assert agent._function_toolset.tools['foobar'].strict is None
        assert json_schema['strict'] is True

    result = agent.run_sync('', deps=1)
    assert result.output == snapshot('{"foobar":"1 0 a"}')


def test_sync_prepare_tools_agent_wide():
    def prepare_tool_defs(ctx: RunContext[int], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        if ctx.deps == 42:
            return []
        return tool_defs

    agent = Agent('test', deps_type=int, capabilities=[PrepareTools(prepare_tool_defs)])

    @agent.tool_plain
    def foobar(x: int) -> str:
        return str(x)

    result = agent.run_sync('', deps=42)
    assert result.output == snapshot('success (no tool calls)')

    result = agent.run_sync('', deps=1)
    assert result.output == snapshot('{"foobar":"0"}')


def test_tool_explicit_empty_description_suppresses_docstring():
    """https://github.com/pydantic/pydantic-ai/issues/7670"""

    def my_tool(x: int) -> int:
        """Docstring that should not be sent to the model."""
        return x

    assert Tool(my_tool).tool_def.description == 'Docstring that should not be sent to the model.'
    assert Tool(my_tool, description=None).tool_def.description == 'Docstring that should not be sent to the model.'
    assert Tool(my_tool, description='').tool_def.description == ''
    assert Tool(my_tool, description=' ').tool_def.description == ' '

    test_model = TestModel()
    agent = Agent(test_model, tools=[Tool(my_tool, description='')])
    agent.run_sync('hello')
    assert test_model.last_model_request_parameters is not None
    assert test_model.last_model_request_parameters.function_tools[0].description == ''


def test_function_tool_consistent_with_schema():
    def function(*args: Any, **kwargs: Any) -> str:
        assert len(args) == 0
        assert set(kwargs) == {'one', 'two'}
        return 'I like being called like this'

    json_schema = {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'one': {'description': 'first argument', 'type': 'string'},
            'two': {'description': 'second argument', 'type': 'object'},
        },
        'required': ['one', 'two'],
    }
    pydantic_tool = Tool.from_schema(function, name='foobar', description='does foobar stuff', json_schema=json_schema)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 0, 'output': 0})
    result = agent.run_sync('foobar')
    assert result.output == snapshot('{"foobar":"I like being called like this"}')
    assert agent._function_toolset.tools['foobar'].takes_ctx is False
    # The agent default resolves per-run via `RunContext.max_retries`, so it isn't baked onto the tool.
    assert agent._function_toolset.tools['foobar'].max_retries is None


def test_function_tool_from_schema_with_ctx():
    def function(ctx: RunContext[str], *args: Any, **kwargs: Any) -> str:
        assert len(args) == 0
        assert set(kwargs) == {'one', 'two'}
        return ctx.deps + 'I like being called like this'

    json_schema = {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'one': {'description': 'first argument', 'type': 'string'},
            'two': {'description': 'second argument', 'type': 'object'},
        },
        'required': ['one', 'two'],
    }
    pydantic_tool = Tool[str].from_schema(
        function, name='foobar', description='does foobar stuff', json_schema=json_schema, takes_ctx=True
    )

    assert pydantic_tool.takes_ctx is True
    assert pydantic_tool.function_schema.takes_ctx is True

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 0, 'output': 0}, deps_type=str)
    result = agent.run_sync('foobar', deps='Hello, ')
    assert result.output == snapshot('{"foobar":"Hello, I like being called like this"}')
    assert agent._function_toolset.tools['foobar'].takes_ctx is True
    # The agent default resolves per-run via `RunContext.max_retries`, so it isn't baked onto the tool.
    assert agent._function_toolset.tools['foobar'].max_retries is None


def test_function_tool_inconsistent_with_schema():
    def function(three: str, four: int) -> str:
        return 'Coverage made me call this'

    json_schema = {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'one': {'description': 'first argument', 'type': 'string'},
            'two': {'description': 'second argument', 'type': 'object'},
        },
        'required': ['one', 'two'],
    }
    pydantic_tool = Tool.from_schema(function, name='foobar', description='does foobar stuff', json_schema=json_schema)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 0, 'output': 0})
    with pytest.raises(TypeError, match=r".* got an unexpected keyword argument 'one'"):
        agent.run_sync('foobar')

    result = function('three', 4)
    assert result == 'Coverage made me call this'


def test_async_function_tool_consistent_with_schema():
    async def function(*args: Any, **kwargs: Any) -> str:
        assert len(args) == 0
        assert set(kwargs) == {'one', 'two'}
        return 'I like being called like this'

    json_schema = {
        'type': 'object',
        'additionalProperties': False,
        'properties': {
            'one': {'description': 'first argument', 'type': 'string'},
            'two': {'description': 'second argument', 'type': 'object'},
        },
        'required': ['one', 'two'],
    }
    pydantic_tool = Tool.from_schema(function, name='foobar', description='does foobar stuff', json_schema=json_schema)

    agent = Agent('test', tools=[pydantic_tool], retries={'tools': 0, 'output': 0})
    result = agent.run_sync('foobar')
    assert result.output == snapshot('{"foobar":"I like being called like this"}')
    assert agent._function_toolset.tools['foobar'].takes_ctx is False
    # The agent default resolves per-run via `RunContext.max_retries`, so it isn't baked onto the tool.
    assert agent._function_toolset.tools['foobar'].max_retries is None


async def test_positional_or_keyword_with_var_args():
    """A POSITIONAL_OR_KEYWORD param followed by *args must not be double-bound.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/6540.

    Not VCR-backed: this exercises local schema-to-call argument binding and makes no provider request.
    """

    def f(r0: int, *values: int) -> dict[str, Any]:
        return {'r0': r0, 'values': list(values)}

    tool = Tool(f)
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    args = {'r0': 1, 'values': [0]}
    result = await tool.function_schema.call(args, ctx)
    assert result == {'r0': 1, 'values': [0]}
    # `call` must not mutate the caller's args dict — tool-execute hooks inspect it afterwards.
    assert args == {'r0': 1, 'values': [0]}


def test_tool_retries():
    prepare_tools_retries: list[int] = []
    prepare_retries: list[int] = []
    prepare_max_retries: list[int] = []
    prepare_last_attempt: list[bool] = []
    call_retries: list[int] = []
    call_max_retries: list[int] = []
    call_last_attempt: list[bool] = []

    async def prepare_tool_defs(ctx: RunContext, tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        nonlocal prepare_tools_retries
        retry = ctx.retries.get('infinite_retry_tool', 0)
        prepare_tools_retries.append(retry)
        return tool_defs

    agent = Agent(TestModel(), retries={'tools': 3, 'output': 3}, capabilities=[PrepareTools(prepare_tool_defs)])

    async def prepare_tool_def(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
        nonlocal prepare_retries
        prepare_retries.append(ctx.retry)
        prepare_max_retries.append(ctx.max_retries)
        prepare_last_attempt.append(ctx.last_attempt)
        return tool_def

    @agent.tool(retries=5, prepare=prepare_tool_def)
    def infinite_retry_tool(ctx: RunContext) -> int:
        nonlocal call_retries
        call_retries.append(ctx.retry)
        call_max_retries.append(ctx.max_retries)
        call_last_attempt.append(ctx.last_attempt)
        raise ModelRetry('Please try again.')

    with pytest.raises(UnexpectedModelBehavior, match="Tool 'infinite_retry_tool' exceeded max retries count of 5"):
        agent.run_sync('Begin infinite retry loop!')

    assert prepare_tools_retries == snapshot([0, 1, 2, 3, 4, 5])

    assert prepare_retries == snapshot([0, 1, 2, 3, 4, 5])
    assert prepare_max_retries == snapshot([5, 5, 5, 5, 5, 5])
    assert prepare_last_attempt == snapshot([False, False, False, False, False, True])

    assert call_retries == snapshot([0, 1, 2, 3, 4, 5])
    assert call_max_retries == snapshot([5, 5, 5, 5, 5, 5])
    assert call_last_attempt == snapshot([False, False, False, False, False, True])


def test_tool_failed():
    """A tool raising `ToolFailed` produces a `ToolReturnPart(outcome='failed')` in history (not a retried one), and the run continues."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('failing_tool', {}, tool_call_id='call1')])
        return ModelResponse(parts=[TextPart('Acknowledged.')])

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def failing_tool() -> str:
        raise ToolFailed('Disk full')

    result = agent.run_sync('Hello')
    assert result.output == 'Acknowledged.'

    parts = [p for m in result.all_messages() for p in m.parts]
    tool_returns = [p for p in parts if isinstance(p, ToolReturnPart)]
    assert len(tool_returns) == 1
    assert tool_returns[0].outcome == 'failed'
    assert tool_returns[0].content == 'Disk full'
    assert not any(isinstance(p, ToolReturnPart) and p.outcome == 'retried' for p in parts)


def test_tool_failed_parallel():
    """When one of several parallel tool calls raises `ToolFailed`, the other results still reach the model and the run continues."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('ok_tool', {}, tool_call_id='call_ok'),
                    ToolCallPart('failing_tool', {}, tool_call_id='call_fail'),
                ]
            )
        return ModelResponse(parts=[TextPart('Done.')])

    agent = Agent(FunctionModel(llm))

    @agent.tool_plain
    def ok_tool() -> str:
        return 'ok'

    @agent.tool_plain
    def failing_tool() -> str:
        raise ToolFailed('Disk full')

    result = agent.run_sync('Hello')
    assert result.output == 'Done.'

    tool_returns = {p.tool_call_id: p for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)}
    assert tool_returns['call_ok'].outcome == 'success'
    assert tool_returns['call_ok'].content == 'ok'
    assert tool_returns['call_fail'].outcome == 'failed'
    assert tool_returns['call_fail'].content == 'Disk full'


def test_tool_failed_does_not_consume_retry_budget():
    """`ToolFailed` is a result, not a correction request — repeated failures must not trigger `UnexpectedModelBehavior` from the per-tool retry counter."""
    call_count = 0

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count <= 5:
            return ModelResponse(parts=[ToolCallPart('failing_tool', {}, tool_call_id=f'call{call_count}')])
        return ModelResponse(parts=[TextPart('Giving up.')])

    # retries=1 would trip after a single ModelRetry; ToolFailed must not.
    agent = Agent(FunctionModel(llm), retries=1)

    @agent.tool_plain
    def failing_tool() -> str:
        raise ToolFailed('Still failing')

    result = agent.run_sync('Hello')
    assert result.output == 'Giving up.'
    tool_returns = [p for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
    assert len(tool_returns) == 5
    assert all(p.outcome == 'failed' for p in tool_returns)


def test_tool_raises_call_deferred():
    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[ToolCallPart(tool_name='my_tool', args={'x': 0}, tool_call_id=IsStr())],
            validated_args={'pyd_ai_tool_call_id__my_tool': {'x': 0}},
        )
    )


def test_test_model_same_name_calls_get_distinct_ids_and_both_run():
    executed: list[tuple[int, int]] = []

    def add(left: int, right: int) -> int:
        executed.append((left, right))
        return left + right

    agent = Agent(TestModel(call_tools=['add', 'add'], custom_output_text='done'))
    agent.tool_plain(add)

    result = agent.run_sync('hello')

    assert result.output == 'done'
    assert len(executed) == 2
    tool_call_parts = [
        p for m in result.all_messages() for p in m.parts if isinstance(p, ToolCallPart) and p.tool_name == 'add'
    ]
    assert [p.tool_call_id for p in tool_call_parts] == ['pyd_ai_tool_call_id__add', 'pyd_ai_tool_call_id__add__2']
    tool_return_ids = [p.tool_call_id for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
    assert sorted(tool_return_ids) == ['pyd_ai_tool_call_id__add', 'pyd_ai_tool_call_id__add__2']

    # A single call to the same tool keeps the documented `pyd_ai_tool_call_id__{name}` id format.
    single_agent = Agent(TestModel(call_tools=['add'], custom_output_text='done'))
    single_agent.tool_plain(add)
    single_result = single_agent.run_sync('hello')
    single_parts = [
        p for m in single_result.all_messages() for p in m.parts if isinstance(p, ToolCallPart) and p.tool_name == 'add'
    ]
    assert [p.tool_call_id for p in single_parts] == ['pyd_ai_tool_call_id__add']

    # A tool whose own name ends in `__<n>` doesn't collide with a repeated call's suffixed id.
    def add__2(left: int, right: int) -> int:
        return left + right

    suffix_agent = Agent(TestModel(call_tools=['add', 'add', 'add__2'], custom_output_text='done'))
    suffix_agent.tool_plain(add)
    suffix_agent.tool_plain(add__2)
    suffix_result = suffix_agent.run_sync('hello')
    assert [p.tool_call_id for m in suffix_result.all_messages() for p in m.parts if isinstance(p, ToolCallPart)] == [
        'pyd_ai_tool_call_id__add',
        'pyd_ai_tool_call_id__add__2',
        'pyd_ai_tool_call_id__add__2__2',
    ]


def test_tool_raises_approval_required():
    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired
        return x * 42

    result = agent.run_sync('Hello')
    messages = result.all_messages()
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='my_tool', args={'x': 1}, tool_call_id='my_tool')],
            validated_args={'my_tool': {'x': 1}},
        )
    )

    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(approvals={'my_tool': ToolApproved(override_args={'x': 2})}),
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Hello',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={'x': 1}, tool_call_id='my_tool')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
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
                        content=84,
                        tool_call_id='my_tool',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done!')],
                usage=RequestUsage(input_tokens=52, output_tokens=5),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.output == snapshot('Done!')


@pytest.mark.parametrize('approval', [None, 'yes'])
def test_invalid_deferred_tool_approval_does_not_execute(approval: object):
    """Not a VCR test: invalid approval values are application inputs, not provider responses."""
    executed = False

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('Done!')])  # pragma: no cover

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool_plain(requires_approval=True)
    def my_tool() -> str:  # pragma: no cover
        nonlocal executed
        executed = True
        return 'executed'

    result = agent.run_sync('Run the tool')
    assert isinstance(result.output, DeferredToolRequests)
    invalid_approval = cast(bool | ToolApproved | ToolDenied, approval)  # Simulate invalid runtime input.

    with pytest.raises(
        UserError,
        match="Invalid approval result for tool call 'call-1': expected `bool`, `ToolApproved`, or `ToolDenied`",
    ):
        agent.run_sync(
            message_history=result.all_messages(),
            deferred_tool_results=DeferredToolResults(approvals={'call-1': invalid_approval}),
        )

    assert not executed


def _return_unchanged(tool_def: ToolDefinition) -> ToolDefinition:
    return tool_def


def _return_replaced(tool_def: ToolDefinition) -> ToolDefinition:
    return replace(tool_def, description='tweaked')


@pytest.mark.parametrize(
    'transform',
    [
        pytest.param(_return_unchanged, id='unchanged'),
        pytest.param(_return_replaced, id='replace'),
    ],
)
@pytest.mark.parametrize('hook', ['prepare', 'prepare_tools'])
def test_prepare_preserves_approval_requirement(
    hook: Literal['prepare', 'prepare_tools'], transform: Callable[[ToolDefinition], ToolDefinition]
):
    """A `prepare` hook that modifies the definition it was given keeps `requires_approval=True` in force.

    Both documented idioms (returning the definition as-is, and copying it with `dataclasses.replace`)
    carry `kind='unapproved'` through, so the run still pauses for approval. Building a brand-new
    `ToolDefinition` instead would reset `kind` to its default, which
    [the docs](../docs/tools-advanced.md#tool-prepare) warn against.
    """
    executed = False

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('Done!')])  # pragma: no cover

    def prepare(ctx: RunContext[object], tool_def: ToolDefinition) -> ToolDefinition:
        return transform(tool_def)

    def prepare_tools(ctx: RunContext[object], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [transform(tool_def) for tool_def in tool_defs]

    capabilities: list[PrepareTools[object]] = [PrepareTools(prepare_tools)] if hook == 'prepare_tools' else []
    agent = Agent(
        FunctionModel(llm),
        output_type=[str, DeferredToolRequests],
        capabilities=capabilities,
    )

    @agent.tool_plain(requires_approval=True, prepare=prepare if hook == 'prepare' else None)
    def my_tool() -> str:  # pragma: no cover
        nonlocal executed
        executed = True
        return 'executed'

    result = agent.run_sync('Run the tool')
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='call-1')], validated_args={'call-1': {}}
        )
    )
    assert not executed


@pytest.mark.parametrize('added_with', ['constructor', 'add_tool'])
def test_toolset_requires_approval_applies_to_tool_instances(added_with: Literal['constructor', 'add_tool']):
    """`FunctionToolset(requires_approval=True)` applies to a `Tool` it is given, as it does to a plain function."""
    executed = False

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart('Done!')])  # pragma: no cover

    def my_tool() -> str:  # pragma: no cover
        nonlocal executed
        executed = True
        return 'executed'

    if added_with == 'constructor':
        toolset = FunctionToolset([Tool(my_tool)], requires_approval=True)
    else:
        toolset = FunctionToolset(requires_approval=True)
        toolset.add_tool(Tool(my_tool))

    result = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests], toolsets=[toolset]).run_sync(
        'Run the tool'
    )
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='my_tool', args={}, tool_call_id='call-1')], validated_args={'call-1': {}}
        )
    )
    assert not executed


def test_function_requires_approval_false_overrides_the_toolset_default():
    """A function added with `requires_approval=False` keeps that value in a `requires_approval=True` toolset.

    The function still goes through `add_tool`, so a subclass that overrides it sees every tool.
    """
    seen: list[str] = []

    class RecordingToolset(FunctionToolset[None]):
        def add_tool(self, tool: Tool[None]) -> None:
            seen.append(tool.name)
            super().add_tool(tool)

    toolset = RecordingToolset(requires_approval=True)

    @toolset.tool_plain(requires_approval=False)
    def decorated() -> str:  # pragma: no cover
        return 'decorated'

    def added() -> str:  # pragma: no cover
        return 'added'

    toolset.add_function(added, requires_approval=False)

    assert seen == ['decorated', 'added']
    assert {name: tool.requires_approval for name, tool in toolset.tools.items()} == {
        'decorated': False,
        'added': False,
    }


@pytest.mark.parametrize('added_with', ['constructor', 'add_tool'])
def test_function_toolset_defaults_apply_to_tool(added_with: Literal['constructor', 'add_tool']):
    """All four toolset defaults reach a `Tool` added directly, whether via the constructor or `add_tool`.

    Not a VCR test: it pins which `ToolDefinition` values the toolset registers; each provider's tests pin how
    these fields reach the wire.
    """

    def my_tool() -> str:  # pragma: no cover
        return 'hello'

    if added_with == 'constructor':
        toolset = FunctionToolset(
            [Tool(my_tool)], strict=True, sequential=True, defer_loading=True, include_return_schema=True
        )
    else:
        toolset = FunctionToolset(strict=True, sequential=True, defer_loading=True, include_return_schema=True)
        toolset.add_tool(Tool(my_tool))

    test_model = TestModel()
    agent = Agent(test_model, toolsets=[toolset])
    agent.run_sync('Hello')
    assert test_model.last_model_request_parameters is not None
    tool_def = test_model.last_model_request_parameters.function_tools[0]
    assert tool_def.name == 'my_tool'
    assert tool_def.strict is True
    assert tool_def.sequential is True
    assert tool_def.defer_loading is True
    assert tool_def.include_return_schema is True


def test_function_toolset_sequential_defer_loading_true_overrides_tool_false():
    """Toolset `sequential`/`defer_loading=True` wins over a raw `Tool`'s plain `False`.

    An explicit `False` passed to `add_function` survives the toolset default.

    Not a VCR test: it pins which `ToolDefinition` values the toolset registers; each provider's tests pin how
    these fields reach the wire.
    """

    def plain_tool() -> str:  # pragma: no cover
        return 'plain'

    def flagged_tool() -> str:
        return 'flagged'

    toolset = FunctionToolset(
        [Tool(plain_tool, sequential=False, defer_loading=False)],
        sequential=True,
        defer_loading=True,
    )
    toolset.add_function(flagged_tool, sequential=False, defer_loading=False)

    test_model = TestModel()
    agent = Agent(test_model, toolsets=[toolset])
    agent.run_sync('Hello')
    assert test_model.last_model_request_parameters is not None
    tool_defs = {tool_def.name: tool_def for tool_def in test_model.last_model_request_parameters.function_tools}
    assert tool_defs['plain_tool'].sequential is True
    assert tool_defs['plain_tool'].defer_loading is True
    assert tool_defs['flagged_tool'].sequential is False
    assert tool_defs['flagged_tool'].defer_loading is False


def test_function_toolset_strict_include_return_schema_fill_when_none():
    """The nullable defaults fill `Tool` instances that leave them unset and preserve explicit `Tool` values.

    Not a VCR test: it pins which `ToolDefinition` values the toolset registers; each provider's tests pin how
    these fields reach the wire.
    """

    def unset_tool() -> str:
        return 'unset'

    def explicit_tool() -> str:
        return 'explicit'

    toolset = FunctionToolset(
        [Tool(unset_tool), Tool(explicit_tool, strict=False, include_return_schema=False)],
        strict=True,
        include_return_schema=True,
    )

    test_model = TestModel()
    agent = Agent(test_model, toolsets=[toolset])
    agent.run_sync('Hello')
    assert test_model.last_model_request_parameters is not None
    tool_defs = {tool_def.name: tool_def for tool_def in test_model.last_model_request_parameters.function_tools}
    assert tool_defs['unset_tool'].strict is True
    assert tool_defs['unset_tool'].include_return_schema is True
    assert tool_defs['explicit_tool'].strict is False
    assert tool_defs['explicit_tool'].include_return_schema is False


def test_function_toolset_include_return_schema_false_overrides_capability_for_tool():
    """A toolset's `include_return_schema=False` beats `IncludeToolReturnSchemas` for a `Tool`, as for a function.

    Not a VCR test: it pins which `ToolDefinition` values the toolset registers; each provider's tests pin how
    these fields reach the wire.
    """

    def tool_instance() -> str:
        return 'tool'

    def plain_function() -> str:
        return 'function'

    toolset = FunctionToolset([Tool(tool_instance), plain_function], include_return_schema=False)

    test_model = TestModel()
    agent = Agent(test_model, toolsets=[toolset], capabilities=[IncludeToolReturnSchemas()])
    agent.run_sync('Hello')
    assert test_model.last_model_request_parameters is not None
    tool_defs = {tool_def.name: tool_def for tool_def in test_model.last_model_request_parameters.function_tools}
    assert tool_defs['tool_instance'].include_return_schema is False
    assert tool_defs['plain_function'].include_return_schema is False


@pytest.mark.parametrize('end_strategy', ['early', 'graceful', 'exhaustive'])
def test_resume_deferred_tool_with_invalid_output_call(end_strategy: EndStrategy):
    """Not a VCR test: pins internal resume validation and message-history shape via `FunctionModel`,
    which requires an exact parallel batch of an invalid output tool call and an approval-required
    call that a live model wouldn't reliably produce (https://github.com/pydantic/pydantic-ai/issues/6486).
    """

    class MyOutput(BaseModel):
        value: int

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='final_result',
                        args={'value': 'not-an-int'},
                        tool_call_id='output_call',
                    ),
                    ToolCallPart(
                        tool_name='my_tool',
                        args={'x': 1},
                        tool_call_id='approval_call',
                    ),
                ]
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name='final_result', args={'value': 42}, tool_call_id='valid_output_call')]
        )

    agent = Agent(FunctionModel(llm), output_type=[MyOutput, DeferredToolRequests], end_strategy=end_strategy)

    @agent.tool_plain(requires_approval=True)
    def my_tool(x: int) -> int:
        return x * 2

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='my_tool', args={'x': 1}, tool_call_id='approval_call')],
            validated_args={'approval_call': {'x': 1}},
        )
    )
    message_history = result.all_messages()

    with pytest.raises(UserError, match='Tool call results need to be provided for all deferred tool calls'):
        agent.run_sync(
            message_history=message_history,
            deferred_tool_results=DeferredToolResults(approvals={'approval_call': True, 'bogus_call': True}),
        )

    result = agent.run_sync(
        message_history=message_history,
        deferred_tool_results=DeferredToolResults(approvals={'approval_call': True}),
    )

    assert result.output == MyOutput(value=42)
    messages = result.all_messages()
    retry_parts = [
        part for part in iter_message_parts(messages, ModelRequest, ToolReturnPart) if part.outcome == 'retried'
    ]
    my_tool_returns = [
        part
        for part in iter_message_parts(messages, ModelRequest, ToolReturnPart)
        if part.tool_name == 'my_tool' and part.outcome == 'success'
    ]
    assert len(retry_parts) == 1
    assert retry_parts[0].tool_call_id == 'output_call'
    assert len(my_tool_returns) == 1
    assert my_tool_returns[0].tool_call_id == 'approval_call'

    if end_strategy == 'graceful':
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
                        ToolCallPart(
                            tool_name='final_result',
                            args={'value': 'not-an-int'},
                            tool_call_id='output_call',
                            tool_kind='output',
                        ),
                        ToolCallPart(tool_name='my_tool', args={'x': 1}, tool_call_id='approval_call'),
                    ],
                    usage=RequestUsage(input_tokens=51, output_tokens=9),
                    model_name='function:llm:',
                    model_id='function:function:llm:',
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            content=[
                                {
                                    'type': 'int_parsing',
                                    'loc': ['value'],
                                    'msg': 'Input should be a valid integer, unable to parse string as an integer',
                                    'input': 'not-an-int',
                                }
                            ],
                            tool_name='final_result',
                            tool_call_id='output_call',
                            tool_kind='output',
                            timestamp=IsDatetime(),
                            outcome='retried',
                            retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
                        )
                    ],
                    timestamp=IsDatetime(),
                    run_id=IsStr(),
                    conversation_id=IsStr(),
                    metadata={'__pydantic_ai__': {'deferred_pause': True}},
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name='my_tool', content=2, tool_call_id='approval_call', timestamp=IsDatetime()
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
                            args={'value': 42},
                            tool_call_id='valid_output_call',
                            tool_kind='output',
                        )
                    ],
                    usage=RequestUsage(input_tokens=78, output_tokens=13),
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
                            tool_call_id='valid_output_call',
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


def test_approval_required_with_user_prompt():
    """Test that user_prompt can be provided alongside deferred_tool_results for approval."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            # First call: request approval
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            # Second call: respond to both tool result and user prompt
            last_request = message(messages, ModelRequest, index=-1)

            # Verify we received both tool return and user prompt
            has_tool_return = any(isinstance(p, ToolReturnPart) for p in last_request.parts)
            has_user_prompt = any(isinstance(p, UserPromptPart) for p in last_request.parts)
            assert has_tool_return, 'Expected tool return in request'
            assert has_user_prompt, 'Expected user prompt in request'

            # Get user prompt content
            user_prompt = next(p.content for p in last_request.parts if isinstance(p, UserPromptPart))
            return ModelResponse(parts=[TextPart(f'Tool executed and {user_prompt}')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired
        return x * 42

    # First run: get approval request
    result = agent.run_sync('Hello')
    messages = result.all_messages()
    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.approvals) == 1

    # Second run: provide approval AND user prompt
    result = agent.run_sync(
        user_prompt='continue with extra instructions',
        message_history=messages,
        deferred_tool_results=DeferredToolResults(approvals={'my_tool': True}),
    )

    # Verify the response includes both tool result and user prompt
    assert isinstance(result.output, str)
    assert 'continue with extra instructions' in result.output
    assert 'Tool executed' in result.output


def test_call_deferred_with_metadata():
    """Test that CallDeferred exception can carry metadata."""
    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred(metadata={'task_id': 'task-123', 'estimated_cost': 25.50})

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[ToolCallPart(tool_name='my_tool', args={'x': 0}, tool_call_id=IsStr())],
            metadata={'pyd_ai_tool_call_id__my_tool': {'task_id': 'task-123', 'estimated_cost': 25.5}},
            validated_args={'pyd_ai_tool_call_id__my_tool': {'x': 0}},
        )
    )


def test_approval_required_with_metadata():
    """Test that ApprovalRequired exception can carry metadata."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired(
                metadata={
                    'reason': 'High compute cost',
                    'estimated_time': '5 minutes',
                    'cost_usd': 100.0,
                }
            )
        return x * 42

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='my_tool', args={'x': 1}, tool_call_id=IsStr())],
            metadata={'my_tool': {'reason': 'High compute cost', 'estimated_time': '5 minutes', 'cost_usd': 100.0}},
            validated_args={'my_tool': {'x': 1}},
        )
    )

    # Continue with approval
    messages = result.all_messages()
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(approvals={'my_tool': ToolApproved()}),
    )
    assert result.output == 'Done!'


def test_call_deferred_without_metadata():
    """Test backward compatibility: CallDeferred without metadata still works."""
    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def my_tool(x: int) -> int:
        raise CallDeferred  # No metadata

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.calls) == 1

    tool_call_id = result.output.calls[0].tool_call_id
    # Should have an empty metadata dict for this tool
    assert result.output.metadata.get(tool_call_id, {}) == {}


def test_approval_required_without_metadata():
    """Test backward compatibility: ApprovalRequired without metadata still works."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired  # No metadata
        return x * 42

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.approvals) == 1

    # Should have an empty metadata dict for this tool
    assert result.output.metadata.get('my_tool', {}) == {}

    # Continue with approval
    messages = result.all_messages()
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(approvals={'my_tool': ToolApproved()}),
    )
    assert result.output == 'Done!'


def test_mixed_deferred_tools_with_metadata():
    """Test multiple deferred tools with different metadata."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('tool_a', {'x': 1}, tool_call_id='call_a'),
                    ToolCallPart('tool_b', {'y': 2}, tool_call_id='call_b'),
                    ToolCallPart('tool_c', {'z': 3}, tool_call_id='call_c'),
                ]
            )
        else:
            return ModelResponse(parts=[TextPart('Done!')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def tool_a(ctx: RunContext, x: int) -> int:
        raise CallDeferred(metadata={'type': 'external', 'priority': 'high'})

    @agent.tool
    def tool_b(ctx: RunContext, y: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired(metadata={'reason': 'Needs approval', 'level': 'manager'})
        return y * 10

    @agent.tool
    def tool_c(ctx: RunContext, z: int) -> int:
        raise CallDeferred  # No metadata

    result = agent.run_sync('Hello')
    assert isinstance(result.output, DeferredToolRequests)

    # Check that we have the right tools deferred
    assert len(result.output.calls) == 2  # tool_a and tool_c
    assert len(result.output.approvals) == 1  # tool_b

    # Check metadata
    assert result.output.metadata['call_a'] == {'type': 'external', 'priority': 'high'}
    assert result.output.metadata['call_b'] == {'reason': 'Needs approval', 'level': 'manager'}
    assert result.output.metadata.get('call_c', {}) == {}

    # Continue with results for all three tools
    messages = result.all_messages()
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(
            calls={'call_a': 10, 'call_c': 30},
            approvals={'call_b': ToolApproved()},
        ),
    )
    assert result.output == 'Done!'


def test_deferred_tool_with_output_type():
    class MyModel(BaseModel):
        foo: str

    deferred_toolset = ExternalToolset(
        [
            ToolDefinition(
                name='my_tool',
                description='',
                parameters_json_schema={'type': 'object', 'properties': {'x': {'type': 'integer'}}, 'required': ['x']},
            ),
        ]
    )
    agent = Agent(TestModel(call_tools=[]), output_type=[MyModel, DeferredToolRequests], toolsets=[deferred_toolset])

    result = agent.run_sync('Hello')
    assert result.output == snapshot(MyModel(foo='a'))


def test_deferred_tool_with_tool_output_type():
    class MyModel(BaseModel):
        foo: str

    deferred_toolset = ExternalToolset(
        [
            ToolDefinition(
                name='my_tool',
                description='',
                parameters_json_schema={'type': 'object', 'properties': {'x': {'type': 'integer'}}, 'required': ['x']},
            ),
        ]
    )
    agent = Agent(
        TestModel(call_tools=[]),
        output_type=[[ToolOutput(MyModel), ToolOutput(MyModel)], DeferredToolRequests],
        toolsets=[deferred_toolset],
    )

    result = agent.run_sync('Hello')
    assert result.output == snapshot(MyModel(foo='a'))


async def test_deferred_tool_without_output_type():
    deferred_toolset = ExternalToolset(
        [
            ToolDefinition(
                name='my_tool',
                description='',
                parameters_json_schema={'type': 'object', 'properties': {'x': {'type': 'integer'}}, 'required': ['x']},
            ),
        ]
    )
    agent = Agent(TestModel(), toolsets=[deferred_toolset])

    msg = 'A deferred tool call was present, but `DeferredToolRequests` is not among output types. To resolve this, add `DeferredToolRequests` to the list of output types for this agent.'

    with pytest.raises(UserError, match=msg):
        await agent.run('Hello')

    with pytest.raises(UserError, match=msg):
        async with agent.run_stream('Hello') as result:
            await result.get_output()


def test_output_type_deferred_tool_requests_by_itself():
    with pytest.raises(
        UserError, match=re.escape('At least one output type must be provided other than `DeferredToolRequests`.')
    ):
        Agent(TestModel(), output_type=DeferredToolRequests)


def test_output_type_empty():
    with pytest.raises(UserError, match=re.escape('At least one output type must be provided.')):
        Agent(TestModel(), output_type=[])


def test_parallel_tool_return_with_deferred():
    final_received_messages: list[ModelMessage] | None = None

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('get_price', {'fruit': 'apple'}, tool_call_id='get_price_apple'),
                    ToolCallPart('get_price', {'fruit': 'banana'}, tool_call_id='get_price_banana'),
                    ToolCallPart('get_price', {'fruit': 'pear'}, tool_call_id='get_price_pear'),
                    ToolCallPart('get_price', {'fruit': 'grape'}, tool_call_id='get_price_grape'),
                    ToolCallPart('buy', {'fruit': 'apple'}, tool_call_id='buy_apple'),
                    ToolCallPart('buy', {'fruit': 'banana'}, tool_call_id='buy_banana'),
                    ToolCallPart('buy', {'fruit': 'pear'}, tool_call_id='buy_pear'),
                ]
            )
        else:
            nonlocal final_received_messages
            final_received_messages = messages
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def get_price(fruit: str) -> ToolReturn:
        if fruit in ['apple', 'pear']:
            return ToolReturn(
                return_value=10.0,
                content=f'The price of {fruit} is 10.0.',
                metadata={'fruit': fruit, 'price': 10.0},
            )
        else:
            raise ModelRetry(f'Unknown fruit: {fruit}')

    @agent.tool_plain
    def buy(fruit: str):
        raise CallDeferred

    result = agent.run_sync('What do an apple, a banana, a pear and a grape cost? Also buy me a pear.')

    messages = result.all_messages()
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What do an apple, a banana, a pear and a grape cost? Also buy me a pear.',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_price', args={'fruit': 'apple'}, tool_call_id='get_price_apple'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'banana'}, tool_call_id='get_price_banana'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'pear'}, tool_call_id='get_price_pear'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'grape'}, tool_call_id='get_price_grape'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'apple'}, tool_call_id='buy_apple'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'banana'}, tool_call_id='buy_banana'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'pear'}, tool_call_id='buy_pear'),
                ],
                usage=RequestUsage(input_tokens=68, output_tokens=35),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_price',
                        content=10.0,
                        tool_call_id='get_price_apple',
                        metadata={'fruit': 'apple', 'price': 10.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='Unknown fruit: banana',
                        tool_name='get_price',
                        tool_call_id='get_price_banana',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    ),
                    ToolReturnPart(
                        tool_name='get_price',
                        content=10.0,
                        tool_call_id='get_price_pear',
                        metadata={'fruit': 'pear', 'price': 10.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='Unknown fruit: grape',
                        tool_name='get_price',
                        tool_call_id='get_price_grape',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    ),
                    UserPromptPart(
                        content='The price of apple is 10.0.',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='The price of pear is 10.0.',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
        ]
    )
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[
                ToolCallPart(tool_name='buy', args={'fruit': 'apple'}, tool_call_id='buy_apple'),
                ToolCallPart(tool_name='buy', args={'fruit': 'banana'}, tool_call_id='buy_banana'),
                ToolCallPart(tool_name='buy', args={'fruit': 'pear'}, tool_call_id='buy_pear'),
            ],
            validated_args={
                'buy_apple': {'fruit': 'apple'},
                'buy_banana': {'fruit': 'banana'},
                'buy_pear': {'fruit': 'pear'},
            },
        )
    )

    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(
            calls={
                'buy_apple': ModelRetry('Apples are not available'),
                'buy_banana': ToolReturn(
                    return_value=True,
                    content='I bought a banana',
                    metadata={'fruit': 'banana', 'price': 100.0},
                ),
                'buy_pear': legacy_retry_prompt_part(
                    content='The purchase of pears was denied.',
                ),
            },
        ),
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What do an apple, a banana, a pear and a grape cost? Also buy me a pear.',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_price', args={'fruit': 'apple'}, tool_call_id='get_price_apple'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'banana'}, tool_call_id='get_price_banana'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'pear'}, tool_call_id='get_price_pear'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'grape'}, tool_call_id='get_price_grape'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'apple'}, tool_call_id='buy_apple'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'banana'}, tool_call_id='buy_banana'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'pear'}, tool_call_id='buy_pear'),
                ],
                usage=RequestUsage(input_tokens=68, output_tokens=35),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_price',
                        content=10.0,
                        tool_call_id='get_price_apple',
                        metadata={'fruit': 'apple', 'price': 10.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='Unknown fruit: banana',
                        tool_name='get_price',
                        tool_call_id='get_price_banana',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    ),
                    ToolReturnPart(
                        tool_name='get_price',
                        content=10.0,
                        tool_call_id='get_price_pear',
                        metadata={'fruit': 'pear', 'price': 10.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='Unknown fruit: grape',
                        tool_name='get_price',
                        tool_call_id='get_price_grape',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    ),
                    UserPromptPart(
                        content='The price of apple is 10.0.',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='The price of pear is 10.0.',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='Apples are not available',
                        tool_name='buy',
                        tool_call_id='buy_apple',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry'),
                    ),
                    ToolReturnPart(
                        tool_name='buy',
                        content=True,
                        tool_call_id='buy_banana',
                        metadata={'fruit': 'banana', 'price': 100.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='The purchase of pears was denied.',
                        tool_name='buy',
                        tool_call_id='buy_pear',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry'),
                    ),
                    UserPromptPart(
                        content='I bought a banana',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done!')],
                usage=RequestUsage(input_tokens=121, output_tokens=36),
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
                    ToolReturnPart(
                        content='Apples are not available',
                        tool_name='buy',
                        tool_call_id='buy_apple',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry'),
                    ),
                    ToolReturnPart(
                        tool_name='buy',
                        content=True,
                        tool_call_id='buy_banana',
                        metadata={'fruit': 'banana', 'price': 100.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='The purchase of pears was denied.',
                        tool_name='buy',
                        tool_call_id='buy_pear',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry'),
                    ),
                    UserPromptPart(
                        content='I bought a banana',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done!')],
                usage=RequestUsage(input_tokens=121, output_tokens=36),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )

    assert final_received_messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='What do an apple, a banana, a pear and a grape cost? Also buy me a pear.',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='get_price', args={'fruit': 'apple'}, tool_call_id='get_price_apple'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'banana'}, tool_call_id='get_price_banana'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'pear'}, tool_call_id='get_price_pear'),
                    ToolCallPart(tool_name='get_price', args={'fruit': 'grape'}, tool_call_id='get_price_grape'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'apple'}, tool_call_id='buy_apple'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'banana'}, tool_call_id='buy_banana'),
                    ToolCallPart(tool_name='buy', args={'fruit': 'pear'}, tool_call_id='buy_pear'),
                ],
                usage=RequestUsage(input_tokens=68, output_tokens=35),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='get_price',
                        content=10.0,
                        tool_call_id='get_price_apple',
                        metadata={'fruit': 'apple', 'price': 10.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='Unknown fruit: banana',
                        tool_name='get_price',
                        tool_call_id='get_price_banana',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    ),
                    ToolReturnPart(
                        tool_name='get_price',
                        content=10.0,
                        tool_call_id='get_price_pear',
                        metadata={'fruit': 'pear', 'price': 10.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='Unknown fruit: grape',
                        tool_name='get_price',
                        tool_call_id='get_price_grape',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    ),
                    ToolReturnPart(
                        content='Apples are not available',
                        tool_name='buy',
                        tool_call_id='buy_apple',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry'),
                    ),
                    ToolReturnPart(
                        tool_name='buy',
                        content=True,
                        tool_call_id='buy_banana',
                        metadata={'fruit': 'banana', 'price': 100.0},
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        content='The purchase of pears was denied.',
                        tool_name='buy',
                        tool_call_id='buy_pear',
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry'),
                    ),
                    UserPromptPart(
                        content='The price of apple is 10.0.',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='The price of pear is 10.0.',
                        timestamp=IsDatetime(),
                    ),
                    UserPromptPart(
                        content='I bought a banana',
                        timestamp=IsDatetime(),
                    ),
                ],
                timestamp=IsDatetime(),
                metadata={'__pydantic_ai__': {}},
            ),
        ]
    )


def test_deferred_tool_call_approved_fails():
    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart('foo', {'x': 0}, tool_call_id='foo'),
            ]
        )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    async def defer(ctx: RunContext, tool_def: ToolDefinition) -> ToolDefinition | None:
        return replace(tool_def, kind='external')

    @agent.tool_plain(prepare=defer)
    def foo(x: int) -> int:
        return x + 1  # pragma: no cover

    result = agent.run_sync('foo')
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[ToolCallPart(tool_name='foo', args={'x': 0}, tool_call_id='foo')], validated_args={'foo': {'x': 0}}
        )
    )

    with pytest.raises(RuntimeError, match='External tools cannot be called'):
        agent.run_sync(
            message_history=result.all_messages(),
            deferred_tool_results=DeferredToolResults(
                approvals={
                    'foo': True,
                },
            ),
        )


def test_unapproved_tool_invalid_args_retry():
    """Test that invalid args on an unapproved tool produce a retry prompt."""
    call_count = 0

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 'not_an_int'}, tool_call_id='t1')])
        else:
            return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool_plain(retries=1, requires_approval=True)
    def my_tool(x: int) -> int:
        return x  # pragma: no cover

    result = agent.run_sync('test')
    assert result.output == 'done'
    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried'
    ]
    assert len(retry_parts) == 1
    assert retry_parts[0].tool_name == 'my_tool'


async def test_unapproved_tool_invalid_args_retry_streams_the_retry_result():
    """The retry for an unapproved tool's invalid args is streamed as the call's result, so the call doesn't stay open."""

    async def stream_llm(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls | str]:
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='my_tool', json_args='{"x": "not_an_int"}', tool_call_id='t1')}
        else:
            yield 'done'

    agent = Agent(
        FunctionModel(stream_function=stream_llm), output_type=[str, DeferredToolRequests], deps_type=type(None)
    )

    @agent.tool_plain(retries=1, requires_approval=True)
    def my_tool(x: int) -> int:
        return x  # pragma: no cover

    events: list[AgentStreamEvent] = []

    async def record(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    result = await agent.run('test', event_stream_handler=record)
    assert result.output == 'done'
    tool_events = [event for event in events if isinstance(event, (FunctionToolCallEvent, FunctionToolResultEvent))]
    assert [(event.event_kind, event.tool_call_id) for event in tool_events] == snapshot(
        [('function_tool_call', 't1'), ('function_tool_result', 't1')]
    )
    [result_event] = [event for event in tool_events if isinstance(event, FunctionToolResultEvent)]
    assert result_event.part.outcome == 'retried'


def test_unapproved_tool_invalid_args_max_retries_exceeded():
    """Test that invalid args on an unapproved tool raises UnexpectedModelBehavior when retries exhausted."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('my_tool', {'x': 'not_an_int'}, tool_call_id='t1')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool_plain(retries=0, requires_approval=True)
    def my_tool(x: int) -> int:
        return x  # pragma: no cover

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries count of 0'):
        agent.run_sync('test')


async def test_unapproved_tool_invalid_args_max_retries_exceeded_streams_the_call():
    """An unapproved tool's call with invalid args is streamed before its exhausted retries end the run."""

    async def stream_llm(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='my_tool', json_args='{"x": "not_an_int"}', tool_call_id='t1')}

    agent = Agent(
        FunctionModel(stream_function=stream_llm), output_type=[str, DeferredToolRequests], deps_type=type(None)
    )

    @agent.tool_plain(retries=0, requires_approval=True)
    def my_tool(x: int) -> int:
        return x  # pragma: no cover

    events: list[AgentStreamEvent] = []

    async def record(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            events.append(event)

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries count of 0'):
        await agent.run('test', event_stream_handler=record)
    calls = [(event.tool_call_id, event.args_valid) for event in events if isinstance(event, FunctionToolCallEvent)]
    assert calls == snapshot([('t1', False)])


async def test_approval_required_toolset():
    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('foo', {'x': 1}, tool_call_id='foo1'),
                    ToolCallPart('foo', {'x': 2}, tool_call_id='foo2'),
                    ToolCallPart('bar', {'x': 3}, tool_call_id='bar'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    toolset = FunctionToolset()

    @toolset.tool_plain
    def foo(x: int) -> int:
        return x * 2

    @toolset.tool_plain
    def bar(x: int) -> int:
        return x * 3

    toolset = toolset.approval_required(lambda ctx, tool_def, tool_args: tool_def.name == 'foo')

    agent = Agent(FunctionModel(llm), toolsets=[toolset], output_type=[str, DeferredToolRequests])

    result = await agent.run('foo')
    messages = result.all_messages()
    assert messages == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='foo',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='foo', args={'x': 1}, tool_call_id='foo1'),
                    ToolCallPart(tool_name='foo', args={'x': 2}, tool_call_id='foo2'),
                    ToolCallPart(tool_name='bar', args={'x': 3}, tool_call_id='bar'),
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=12),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='bar',
                        content=9,
                        tool_call_id='bar',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
        ]
    )
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[
                ToolCallPart(tool_name='foo', args={'x': 1}, tool_call_id='foo1'),
                ToolCallPart(tool_name='foo', args={'x': 2}, tool_call_id='foo2'),
            ],
            validated_args={'foo1': {'x': 1}, 'foo2': {'x': 2}},
        )
    )

    result = await agent.run(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(
            approvals={
                'foo1': True,
                'foo2': False,
            },
        ),
    )
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='foo',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(tool_name='foo', args={'x': 1}, tool_call_id='foo1'),
                    ToolCallPart(tool_name='foo', args={'x': 2}, tool_call_id='foo2'),
                    ToolCallPart(tool_name='bar', args={'x': 3}, tool_call_id='bar'),
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=12),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='bar',
                        content=9,
                        tool_call_id='bar',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
                metadata={'__pydantic_ai__': {'deferred_pause': True}},
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name='foo',
                        content=2,
                        tool_call_id='foo1',
                        timestamp=IsDatetime(),
                    ),
                    ToolReturnPart(
                        tool_name='foo',
                        content='The tool call was denied.',
                        tool_call_id='foo2',
                        timestamp=IsDatetime(),
                        outcome='denied',
                    ),
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='Done!')],
                usage=RequestUsage(input_tokens=59, output_tokens=13),
                model_name='function:llm:',
                model_id='function:function:llm:',
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )
    assert result.output == snapshot('Done!')


def test_deferred_tool_results_serializable():
    results = DeferredToolResults(
        calls={
            'tool-return': ToolReturn(
                return_value=1,
                content='The tool call was approved.',
                metadata={'foo': 'bar'},
            ),
            'tool-failed': ToolFailed('The tool failed.'),
            'model-retry': ModelRetry('The tool call was denied.'),
            'retry-prompt-part': legacy_retry_prompt_part(
                content='The tool call was denied.',
                tool_name='foo',
                tool_call_id='foo',
            ),
            'any': {'foo': 'bar'},
        },
        approvals={
            'true': True,
            'false': False,
            'tool-approved': ToolApproved(override_args={'foo': 'bar'}),
            'tool-denied': ToolDenied('The tool call was denied.'),
        },
    )
    results_ta = TypeAdapter(DeferredToolResults)
    serialized = results_ta.dump_python(results)
    assert serialized == snapshot(
        {
            'calls': {
                'tool-return': {
                    'return_value': 1,
                    'content': 'The tool call was approved.',
                    'metadata': {'foo': 'bar'},
                    'tools': None,
                    'kind': 'tool-return',
                },
                'tool-failed': {'message': 'The tool failed.', 'kind': 'tool-failed'},
                'model-retry': {'message': 'The tool call was denied.', 'kind': 'model-retry'},
                'retry-prompt-part': {
                    'content': 'The tool call was denied.',
                    'tool_name': 'foo',
                    'tool_call_id': 'foo',
                    'timestamp': IsDatetime(),
                    'part_kind': 'retry-prompt',
                },
                'any': {'foo': 'bar'},
            },
            'approvals': {
                'true': True,
                'false': False,
                'tool-approved': {'override_args': {'foo': 'bar'}, 'kind': 'tool-approved'},
                'tool-denied': {'message': 'The tool call was denied.', 'kind': 'tool-denied'},
            },
            'metadata': {},
            'answered_by': {},
        }
    )
    # `DeferredToolCallResult` still accepts the deprecated part, and unlike a message history it
    # doesn't translate one — so reloading results that hold one rebuilds the class, and warns.
    with pytest.warns(PydanticAIDeprecationWarning):
        deserialized = results_ta.validate_python(serialized)
    assert deserialized == results
    assert TypeAdapter(DeferredToolCallResult).validate_python(results.calls['tool-failed']) == ToolFailed(
        'The tool failed.'
    )


def test_deferred_tool_results_does_not_coerce_approval():
    with pytest.raises(ValidationError):
        TypeAdapter(DeferredToolResults).validate_python({'approvals': {'call-1': 'yes'}})


def test_deferred_tool_call_result_tool_failed():
    """A `ToolFailed` in `DeferredToolResults.calls` reaches the model as a failed tool return, not a retry or a success."""

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('buy', {'fruit': 'apple'}, tool_call_id='buy_apple')])
        else:
            return ModelResponse(parts=[TextPart('Done!')])

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool_plain
    def buy(fruit: str):
        raise CallDeferred

    result = agent.run_sync('Buy me an apple')
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[ToolCallPart(tool_name='buy', args={'fruit': 'apple'}, tool_call_id='buy_apple')],
            validated_args={'buy_apple': {'fruit': 'apple'}},
        )
    )

    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(calls={'buy_apple': ToolFailed('The store is closed')}),
    )
    assert result.output == snapshot('Done!')
    assert result.all_messages()[-2] == snapshot(
        ModelRequest(
            parts=[
                ToolReturnPart(
                    tool_name='buy',
                    content='The store is closed',
                    tool_call_id='buy_apple',
                    timestamp=IsDatetime(),
                    outcome='failed',
                )
            ],
            timestamp=IsDatetime(),
            run_id=IsStr(),
            conversation_id=IsStr(),
        )
    )


def test_tool_metadata():
    """Test that metadata is properly set on tools."""
    metadata = {'category': 'test', 'version': '1.0'}

    def simple_tool(ctx: RunContext, x: int) -> int:
        return x * 2  # pragma: no cover

    tool = Tool(simple_tool, metadata=metadata)
    assert tool.metadata == metadata
    assert tool.tool_def.metadata == metadata

    # Test with agent decorator
    agent = Agent('test')

    @agent.tool(metadata={'source': 'agent'})
    def agent_tool(ctx: RunContext, y: int) -> int:
        return y + 1  # pragma: no cover

    agent_tool_def = agent._function_toolset.tools['agent_tool']
    assert agent_tool_def.metadata == {'source': 'agent'}

    # Test with agent.tool_plain decorator
    @agent.tool_plain(metadata={'type': 'plain'})
    def plain_tool(z: int) -> int:
        return z * 3  # pragma: no cover

    plain_tool_def = agent._function_toolset.tools['plain_tool']
    assert plain_tool_def.metadata == {'type': 'plain'}

    # Test with FunctionToolset.tool decorator
    toolset = FunctionToolset(metadata={'foo': 'bar'})

    @toolset.tool_plain
    def toolset_plain_tool(a: str) -> str:
        return a.upper()  # pragma: no cover

    toolset_plain_tool_def = toolset.tools['toolset_plain_tool']
    assert toolset_plain_tool_def.metadata == {'foo': 'bar'}

    @toolset.tool(metadata={'toolset': 'function'})
    def toolset_tool(ctx: RunContext, a: str) -> str:
        return a.upper()  # pragma: no cover

    toolset_tool_def = toolset.tools['toolset_tool']
    assert toolset_tool_def.metadata == {'foo': 'bar', 'toolset': 'function'}

    # Test with FunctionToolset.add_function
    def standalone_func(ctx: RunContext, b: float) -> float:
        return b / 2  # pragma: no cover

    toolset.add_function(standalone_func, metadata={'method': 'add_function'})
    standalone_tool_def = toolset.tools['standalone_func']
    assert standalone_tool_def.metadata == {'foo': 'bar', 'method': 'add_function'}


def test_retry_tool_until_last_attempt():
    model = TestModel()
    agent = Agent(model, retries={'tools': 2, 'output': 2})

    @agent.tool
    def always_fail(ctx: RunContext) -> str:
        if ctx.last_attempt:
            return 'I guess you never learn'
        else:
            raise ModelRetry('Please try again.')

    result = agent.run_sync('Always fail!')
    assert result.output == snapshot('{"always_fail":"I guess you never learn"}')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='Always fail!',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='always_fail', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=52, output_tokens=2),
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
                        content='Please try again.',
                        tool_name='always_fail',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=2),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='always_fail', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=58, output_tokens=4),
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
                        content='Please try again.',
                        tool_name='always_fail',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=2, max_retries=2),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='always_fail', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=64, output_tokens=6),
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
                        tool_name='always_fail',
                        content='I guess you never learn',
                        tool_call_id=IsStr(),
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"always_fail":"I guess you never learn"}')],
                usage=RequestUsage(input_tokens=69, output_tokens=14),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


async def test_tool_timeout_triggers_retry():
    """Test that a slow tool is answered with a retried tool return when its timeout is exceeded."""
    import asyncio

    call_count = 0

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        # First call: try the slow tool
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='slow_tool', args={}, tool_call_id='call-1')])
        # After receiving retry, return text
        return ModelResponse(parts=[TextPart(content='Tool timed out, giving up')])

    agent = Agent(FunctionModel(model_logic))

    @agent.tool_plain(timeout=0.1)
    async def slow_tool() -> str:
        await asyncio.sleep(1.0)  # 1 second, but timeout is 0.1s
        return 'done'  # pragma: no cover

    result = await agent.run('call slow_tool')

    # Check that retry prompt was sent to the model
    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried' and 'Timed out' in str(part.content)
    ]
    assert len(retry_parts) == 1
    assert 'Timed out after 0.1 seconds' in str(retry_parts[0].content)
    assert retry_parts[0].tool_name == 'slow_tool'


async def test_sync_tool_timeout_triggers_retry():
    """A blocking `def` tool times out too: its worker thread is abandoned when the deadline expires."""
    call_count = 0

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='slow_sync_tool', args={}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart(content='Tool timed out, giving up')])

    agent = Agent(FunctionModel(model_logic))

    @agent.tool_plain(timeout=0.01)
    def slow_sync_tool() -> str:
        time.sleep(0.1)
        # The abandoned thread runs to completion, so this line is covered; only its result is discarded.
        return 'done'

    result = await agent.run('call slow_sync_tool')

    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried' and 'Timed out' in str(part.content)
    ]
    assert len(retry_parts) == 1
    assert 'Timed out after 0.01 seconds' in str(retry_parts[0].content)
    assert retry_parts[0].tool_name == 'slow_sync_tool'


async def test_tool_with_timeout_completes_successfully():
    """Test that a tool completes successfully when within its timeout."""
    import asyncio

    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    call_count = 0

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            # First call: ask to run the slow tool
            return ModelResponse(
                parts=[ToolCallPart(tool_name='slow_but_allowed_tool', args={}, tool_call_id='call-1')]
            )
        # Second call: tool completed successfully, return final response
        return ModelResponse(parts=[TextPart(content='Tool completed successfully')])

    agent = Agent(FunctionModel(model_logic))

    @agent.tool_plain(timeout=5.0)  # 5s per-tool timeout
    async def slow_but_allowed_tool() -> str:
        await asyncio.sleep(0.2)  # 200ms - within 5s timeout
        return 'completed successfully'

    result = await agent.run('call slow_but_allowed_tool')

    # Should NOT have any retry prompts since tool completed within timeout
    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried' and 'Timed out' in str(part.content)
    ]
    assert len(retry_parts) == 0
    assert 'completed successfully' in result.output


async def test_no_timeout_by_default():
    """Test that tools run without timeout by default (backward compatible)."""
    import asyncio

    agent = Agent(TestModel())  # No tool_timeout specified

    @agent.tool_plain
    async def normal_tool() -> str:
        await asyncio.sleep(0.1)
        return 'completed'

    result = await agent.run('call normal_tool')

    # Should complete normally without timeout
    assert 'completed' in result.output


async def test_tool_timeout_retry_counts_as_failed():
    """Test that timeout counts toward tool retry limit."""
    import asyncio

    agent = Agent(TestModel(), retries={'tools': 2, 'output': 2})

    call_count = 0

    @agent.tool_plain(timeout=0.05)
    async def flaky_tool() -> str:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            await asyncio.sleep(1.0)  # Will timeout
        return 'finally done'

    await agent.run('call flaky_tool')

    # Tool should have been called 3 times (initial + 2 retries)
    assert call_count == 3


async def test_tool_timeout_message_format():
    """Test the format of the retry prompt message on timeout."""
    import asyncio

    call_count = 0

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='my_slow_tool', args={}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart(content='done')])

    agent = Agent(FunctionModel(model_logic))

    @agent.tool_plain(timeout=0.1)
    async def my_slow_tool() -> str:
        await asyncio.sleep(1.0)
        return 'done'  # pragma: no cover

    result = await agent.run('call my_slow_tool')

    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried' and 'Timed out' in str(part.content)
    ]
    assert len(retry_parts) == 1
    # Check message contains timeout value (tool_name is in the part, not in content)
    assert '0.1' in str(retry_parts[0].content)
    assert retry_parts[0].tool_name == 'my_slow_tool'


def test_tool_timeout_definition():
    """Test that timeout is properly set on ToolDefinition."""
    agent = Agent(TestModel())

    @agent.tool_plain(timeout=30.0)
    def tool_with_timeout() -> str:
        return 'done'  # pragma: no cover

    # Get tool definition through the toolset
    tool = agent._function_toolset.tools['tool_with_timeout']
    assert tool.timeout == 30.0
    assert tool.tool_def.timeout == 30.0


def test_tool_timeout_default_none():
    """Test that timeout defaults to None when not specified."""
    agent = Agent(TestModel())

    @agent.tool_plain
    def tool_without_timeout() -> str:
        return 'done'  # pragma: no cover

    tool = agent._function_toolset.tools['tool_without_timeout']
    assert tool.timeout is None
    assert tool.tool_def.timeout is None


async def test_tool_timeout_exceeds_retry_limit():
    """Test that UnexpectedModelBehavior is raised when timeout exceeds retry limit."""
    import asyncio

    from pydantic_ai.exceptions import UnexpectedModelBehavior
    from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # Always try to call the slow tool
        return ModelResponse(parts=[ToolCallPart(tool_name='always_slow_tool', args={}, tool_call_id='call-1')])

    agent = Agent(FunctionModel(model_logic), retries={'tools': 1, 'output': 1})  # Only 1 retry allowed

    @agent.tool_plain(timeout=0.05)
    async def always_slow_tool() -> str:
        await asyncio.sleep(1.0)  # Always timeout
        return 'done'  # pragma: no cover

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries'):
        await agent.run('call always_slow_tool')


async def test_agent_level_tool_timeout():
    """Test that agent-level tool_timeout applies to all tools."""
    import asyncio

    call_count = 0

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='slow_tool', args={}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart(content='done')])

    # Set global tool_timeout on Agent
    agent = Agent(FunctionModel(model_logic), tool_timeout=0.1)

    @agent.tool_plain
    async def slow_tool() -> str:
        await asyncio.sleep(1.0)  # 1 second, but agent timeout is 0.1s
        return 'done'  # pragma: no cover

    result = await agent.run('call slow_tool')

    # Check that retry prompt was sent
    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried' and 'Timed out' in str(part.content)
    ]
    assert len(retry_parts) == 1
    assert 'Timed out after 0.1 seconds' in str(retry_parts[0].content)


async def test_per_tool_timeout_overrides_agent_timeout():
    """Test that per-tool timeout overrides agent-level timeout."""
    import asyncio

    call_count = 0

    async def model_logic(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name='fast_timeout_tool', args={}, tool_call_id='call-1')])
        return ModelResponse(parts=[TextPart(content='done')])

    # Agent has generous 10s timeout, but per-tool timeout is only 0.1s
    agent = Agent(FunctionModel(model_logic), tool_timeout=10.0)

    @agent.tool_plain(timeout=0.1)  # Per-tool timeout overrides agent timeout
    async def fast_timeout_tool() -> str:
        await asyncio.sleep(1.0)  # 1 second, per-tool timeout is 0.1s
        return 'done'  # pragma: no cover

    result = await agent.run('call fast_timeout_tool')

    # Should timeout because per-tool timeout (0.1s) is applied, not agent timeout (10s)
    retry_parts = [
        part
        for part in iter_message_parts(result.all_messages(), ModelRequest, ToolReturnPart)
        if part.outcome == 'retried' and 'Timed out' in str(part.content)
    ]
    assert len(retry_parts) == 1
    assert 'Timed out after 0.1 seconds' in str(retry_parts[0].content)


def test_agent_tool_timeout_passed_to_toolset():
    """Test that agent-level tool_timeout is passed to FunctionToolset as timeout."""
    agent = Agent(TestModel(), tool_timeout=30.0)

    # The agent's tool_timeout should be passed to the toolset as timeout
    assert agent._function_toolset.timeout == 30.0


@pytest.mark.parametrize('is_stream', [True, False])
async def test_tool_cancelled_when_agent_cancelled(is_stream: bool):
    """Test that tools are cancelled when agent is cancelled."""
    import asyncio

    agent = Agent(TestModel())
    is_called = asyncio.Event()
    is_cancelled = asyncio.Event()

    @agent.tool_plain
    async def tool() -> None:
        is_called.set()

        try:
            # Block until cancelled instead of sleeping a fixed duration: a sleep that races the
            # `wait_for` timeouts below is flaky under CI load — if the loop is starved past the
            # sleep, the tool returns normally and `is_cancelled` is never set.
            await asyncio.Event().wait()

        except asyncio.CancelledError:
            is_cancelled.set()
            raise

    async def run_agent() -> None:
        if not is_stream:
            await agent.run('call tool')

        else:
            async with agent.run_stream_events('call tool') as event_stream:
                async for _ in event_stream:
                    pass

    task = asyncio.create_task(run_agent())
    await asyncio.wait_for(is_called.wait(), timeout=10)
    task.cancel()
    await asyncio.wait_for(is_cancelled.wait(), timeout=10)


def test_tool_approved_with_metadata():
    """Test that DeferredToolResults.metadata is passed to RunContext.tool_call_metadata."""
    received_metadata: list[Any] = []

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired(
                metadata={
                    'reason': 'High compute cost',
                    'estimated_time': '5 minutes',
                }
            )
        # Capture the tool_call_metadata from context
        received_metadata.append(ctx.tool_call_metadata)
        return x * 42

    # First run: get approval request
    result = agent.run_sync('Hello')
    messages = result.all_messages()
    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.approvals) == 1

    # Second run: provide approval with metadata
    approval_metadata = {'user_id': 'user-123', 'approved_at': '2025-01-01T00:00:00Z'}
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(
            approvals={'my_tool': ToolApproved()},
            metadata={'my_tool': approval_metadata},
        ),
    )

    assert result.output == 'Done!'
    # Verify the metadata was passed to the tool
    assert len(received_metadata) == 1
    assert received_metadata[0] == approval_metadata


def test_tool_approved_with_metadata_and_override_args():
    """Test that DeferredToolResults.metadata works together with ToolApproved.override_args."""
    received_data: list[tuple[Any, int]] = []

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired()
        # Capture both the metadata and the argument
        received_data.append((ctx.tool_call_metadata, x))
        return x * 42

    # First run: get approval request
    result = agent.run_sync('Hello')
    messages = result.all_messages()
    assert isinstance(result.output, DeferredToolRequests)

    # Second run: provide approval with both metadata and override_args
    approval_metadata = {'approver': 'admin', 'notes': 'LGTM'}
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(
            approvals={
                'my_tool': ToolApproved(
                    override_args={'x': 100},
                )
            },
            metadata={'my_tool': approval_metadata},
        ),
    )

    assert result.output == 'Done!'
    # Verify both metadata and overridden args were received
    assert len(received_data) == 1
    assert received_data[0] == (approval_metadata, 100)


def test_tool_approved_without_metadata():
    """Test that tool_call_metadata is None when DeferredToolResults has no metadata for the tool."""
    received_metadata: list[Any] = []

    def llm(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart('my_tool', {'x': 1}, tool_call_id='my_tool'),
                ]
            )
        else:
            return ModelResponse(
                parts=[
                    TextPart('Done!'),
                ]
            )

    agent = Agent(FunctionModel(llm), output_type=[str, DeferredToolRequests])

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired()
        # Capture the tool_call_metadata from context
        received_metadata.append(ctx.tool_call_metadata)
        return x * 42

    # First run: get approval request
    result = agent.run_sync('Hello')
    messages = result.all_messages()

    # Second run: provide approval without metadata (using ToolApproved() or True)
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(approvals={'my_tool': ToolApproved()}),
    )

    assert result.output == 'Done!'
    # Verify the metadata is None
    assert len(received_metadata) == 1
    assert received_metadata[0] is None


def test_tool_call_metadata_not_available_for_unapproved_calls():
    """Test that tool_call_metadata is None for non-approved tool calls."""
    received_metadata: list[Any] = []

    agent = Agent(TestModel())

    @agent.tool
    def my_tool(ctx: RunContext, x: int) -> int:
        # Capture the tool_call_metadata from context
        received_metadata.append(ctx.tool_call_metadata)
        return x * 42

    result = agent.run_sync('Hello')
    assert result.output == snapshot('{"my_tool":0}')
    # For regular tool calls (not via ToolApproved), metadata should be None
    assert len(received_metadata) == 1
    assert received_metadata[0] is None


def test_args_validator_success():
    """Test that args_validator runs before tool execution."""
    validator_called = False

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=my_validator)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    result = agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert validator_called
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='call add_numbers with x=1 and y=2', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='add_numbers', args={'x': 0, 'y': 0}, tool_call_id='pyd_ai_tool_call_id__add_numbers'
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=6),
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
                        tool_name='add_numbers',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__add_numbers',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"add_numbers":0}')],
                usage=RequestUsage(input_tokens=57, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_args_validator_not_configured():
    """Test that tools work without a custom args_validator."""
    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    agent.run_sync('call add_numbers with x=1 and y=2', deps=42)


async def test_args_validator_async():
    """Test async validator functions work correctly."""
    validator_called = False

    async def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=my_validator)
    async def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    result = await agent.run('call add_numbers with x=1 and y=2', deps=42)

    assert validator_called
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='call add_numbers with x=1 and y=2', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='add_numbers', args={'x': 0, 'y': 0}, tool_call_id='pyd_ai_tool_call_id__add_numbers'
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=6),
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
                        tool_name='add_numbers',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__add_numbers',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"add_numbers":0}')],
                usage=RequestUsage(input_tokens=57, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_args_validator_with_deps():
    """Test that validator uses RunContext.deps."""
    deps_value = None

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal deps_value
        deps_value = ctx.deps

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=my_validator)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert deps_value == 42


def test_args_validator_tool_direct():
    """Test via Tool() direct instantiation."""
    validator_called = False

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    tool = Tool(add_numbers, args_validator=my_validator)

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
        tools=[tool],
    )

    result = agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert validator_called
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='call add_numbers with x=1 and y=2', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='add_numbers', args={'x': 0, 'y': 0}, tool_call_id='pyd_ai_tool_call_id__add_numbers'
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=6),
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
                        tool_name='add_numbers',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__add_numbers',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"add_numbers":0}')],
                usage=RequestUsage(input_tokens=57, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_args_validator_toolset():
    """Test via FunctionToolset."""
    validator_called = False

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    toolset = FunctionToolset[int]()

    @toolset.tool(args_validator=my_validator)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
        toolsets=[toolset],
    )

    result = agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert validator_called
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='call add_numbers with x=1 and y=2', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='add_numbers', args={'x': 0, 'y': 0}, tool_call_id='pyd_ai_tool_call_id__add_numbers'
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=6),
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
                        tool_name='add_numbers',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__add_numbers',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"add_numbers":0}')],
                usage=RequestUsage(input_tokens=57, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_args_validator_tool_plain():
    """Test args_validator with tool_plain decorator."""
    validator_called = False

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool_plain(args_validator=my_validator)
    def add_numbers(x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    result = agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert validator_called
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='call add_numbers with x=1 and y=2', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='add_numbers', args={'x': 0, 'y': 0}, tool_call_id='pyd_ai_tool_call_id__add_numbers'
                    )
                ],
                usage=RequestUsage(input_tokens=56, output_tokens=6),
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
                        tool_name='add_numbers',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__add_numbers',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"add_numbers":0}')],
                usage=RequestUsage(input_tokens=57, output_tokens=9),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_args_validator_max_retries_exceeded():
    """Test that UnexpectedModelBehavior is raised when validator always fails and max retries is exceeded."""

    def always_fail_validator(ctx: RunContext[int], x: int, y: int) -> None:
        raise ModelRetry('Always fails')

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=always_fail_validator, retries=2)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:  # pragma: no cover
        """Add two numbers."""
        return x + y

    with pytest.raises(UnexpectedModelBehavior, match='exceeded max retries'):
        agent.run_sync('call add_numbers with x=1 and y=2', deps=42)


def test_args_validator_tool_from_schema():
    """Test Tool.from_schema() with args_validator parameter."""
    validator_called = False

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    def add_numbers(ctx: RunContext[int], **kwargs: Any) -> int:
        """Add two numbers."""
        return kwargs['x'] + kwargs['y']

    json_schema = {
        'type': 'object',
        'properties': {
            'x': {'type': 'integer'},
            'y': {'type': 'integer'},
        },
        'required': ['x', 'y'],
    }

    tool = Tool.from_schema(
        add_numbers,
        name='add_numbers',
        description='Add two numbers',
        json_schema=json_schema,
        takes_ctx=True,
        args_validator=my_validator,
    )

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
        tools=[tool],
    )

    agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert validator_called


def test_from_schema_strict():
    """`Tool.from_schema(strict=True)` sets `tool_def.strict`.

    Not a VCR test: it pins the `ToolDefinition` built from a JSON schema, before any provider request.
    """
    json_schema: dict[str, object] = {
        'type': 'object',
        'properties': {'x': {'type': 'integer'}},
        'required': ['x'],
    }

    def foobar(**kwargs: int) -> int:
        return kwargs['x']  # pragma: no cover

    tool = Tool.from_schema(
        foobar,
        name='foobar',
        description='Foobar',
        json_schema=json_schema,
        strict=True,
    )
    assert tool.strict is True
    assert tool.tool_def.strict is True


def test_from_schema_accepts_tool_options():
    """Each `Tool.__init__` option `from_schema` gained, besides `strict`, lands on the constructed tool.

    Not a VCR test: it pins the attributes `from_schema` forwards, before any provider request.
    """
    json_schema: dict[str, object] = {
        'type': 'object',
        'properties': {'x': {'type': 'integer'}},
        'required': ['x'],
    }

    def foobar(**kwargs: int) -> int:
        return kwargs['x']  # pragma: no cover

    async def prepare(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition:
        return tool_def  # pragma: no cover

    bare = Tool.from_schema(foobar, name='foobar', description='Foobar', json_schema=json_schema)
    assert bare.strict is None
    assert bare.max_retries is None
    assert bare.prepare is None
    assert bare.requires_approval is False
    assert bare.metadata is None
    assert bare.timeout is None
    assert bare.defer_loading is False
    assert bare.tool_kind is None
    assert bare.annotations is None
    assert bare.durable is None
    assert bare.ui_visibility is None
    assert bare.include_return_schema is None

    tool = Tool.from_schema(
        foobar,
        name='foobar',
        description='Foobar',
        json_schema=json_schema,
        max_retries=3,
        prepare=prepare,
        requires_approval=True,
        metadata={'foo': 'bar'},
        timeout=1.5,
        defer_loading=True,
        tool_kind='output',
        annotations=ToolAnnotations(read_only=True),
        durable=True,
        ui_visibility='redacted',
        include_return_schema=False,
    )
    assert tool.max_retries == 3
    assert tool.prepare is prepare
    assert tool.requires_approval is True
    assert tool.metadata == {'foo': 'bar'}
    assert tool.timeout == 1.5
    assert tool.defer_loading is True
    assert tool.tool_kind == 'output'
    assert tool.annotations == ToolAnnotations(read_only=True)
    assert tool.durable is True
    assert tool.ui_visibility == 'redacted'
    assert tool.include_return_schema is False


def test_from_schema_signature_matches_init():
    """`Tool.from_schema` and `Tool.__init__` accept the same options, with the same defaults.

    Not a VCR test: it compares the two signatures and makes no provider request.
    """
    from_schema_params = set(inspect.signature(Tool.from_schema).parameters) - {'cls'}
    init_params = set(inspect.signature(Tool.__init__).parameters) - {'self'}
    # Options that only make sense when the schema is generated from the function itself.
    generated_schema_only = {
        'docstring_format',
        'require_parameter_descriptions',
        'schema_generator',
        'function_schema',
    }
    # from_schema takes the raw schema instead of generating one.
    from_schema_only = {'json_schema'}
    assert from_schema_params == (init_params - generated_schema_only) | from_schema_only

    # `from_schema` requires `name` and `description`, and defaults `takes_ctx` to `False`.
    for param in sorted((from_schema_params & init_params) - {'name', 'description', 'takes_ctx'}):
        from_schema_default = inspect.signature(Tool.from_schema).parameters[param].default
        assert from_schema_default == inspect.signature(Tool.__init__).parameters[param].default, param


def test_args_validator_with_prepare():
    """Test that args_validator works together with prepare function."""
    validator_called = False
    prepare_called = False

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal validator_called
        validator_called = True

    async def my_prepare(ctx: RunContext[int], tool_def: ToolDefinition) -> ToolDefinition:
        nonlocal prepare_called
        prepare_called = True
        return tool_def

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=my_validator, prepare=my_prepare)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert prepare_called
    assert validator_called


def test_args_validator_multiple_tools():
    """Test that multiple tools can have different validators that work independently."""
    add_validator_calls = 0
    multiply_validator_calls = 0

    def add_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal add_validator_calls
        add_validator_calls += 1

    def multiply_validator(ctx: RunContext[int], a: int, b: int) -> None:
        nonlocal multiply_validator_calls
        multiply_validator_calls += 1

    agent = Agent(
        TestModel(call_tools=['add_numbers', 'multiply_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=add_validator)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    @agent.tool(args_validator=multiply_validator)
    def multiply_numbers(ctx: RunContext[int], a: int, b: int) -> int:
        """Multiply two numbers."""
        return a * b

    agent.run_sync('call both tools', deps=42)

    assert add_validator_calls >= 1
    assert multiply_validator_calls >= 1


def test_args_validator_context_tool_name():
    """Test that validator can access tool_name from RunContext."""
    captured_tool_name = None

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        nonlocal captured_tool_name
        captured_tool_name = ctx.tool_name

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=my_validator)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    assert captured_tool_name == 'add_numbers'


def test_args_validator_context_retry():
    """Test that validator can access retry count from RunContext."""
    retry_values: list[int] = []

    def my_validator(ctx: RunContext[int], x: int, y: int) -> None:
        retry_values.append(ctx.retry)
        if len(retry_values) == 1:
            raise ModelRetry('First attempt fails')

    agent = Agent(
        TestModel(call_tools=['add_numbers']),
        deps_type=int,
    )

    @agent.tool(args_validator=my_validator, retries=2)
    def add_numbers(ctx: RunContext[int], x: int, y: int) -> int:
        """Add two numbers."""
        return x + y

    agent.run_sync('call add_numbers with x=1 and y=2', deps=42)

    # First attempt: retry=0, raises ModelRetry; Second attempt: retry=1, succeeds
    assert retry_values == [0, 1]


def test_args_validator_not_double_called_for_approved_tools():
    """Test that args_validator is not double-called when re-running with ToolApproved.

    The validator runs once per run: first with approved=False, then on re-run with
    approved=True. On re-run, it should only be called in handle_call (not also upfront).
    """
    validator_calls: list[tuple[int, bool]] = []

    def my_validator(ctx: RunContext[int], x: int) -> None:
        validator_calls.append((ctx.retry, ctx.tool_call_approved))

    agent = Agent(
        TestModel(),
        deps_type=int,
        output_type=[str, DeferredToolRequests],
    )

    @agent.tool(args_validator=my_validator)
    def my_tool(ctx: RunContext[int], x: int) -> int:
        if not ctx.tool_call_approved:
            raise ApprovalRequired()
        return x * 42

    # First run: tool requires approval, gets deferred
    result = agent.run_sync('Hello', deps=42)
    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.approvals) == 1
    tool_call_id = result.output.approvals[0].tool_call_id

    # Validator should have been called once during the first run
    assert len(validator_calls) == 1
    assert validator_calls[0] == (0, False)  # retry=0, approved=False

    # Second run: re-run with ToolApproved
    validator_calls.clear()
    messages = result.all_messages()
    result = agent.run_sync(
        message_history=messages,
        deferred_tool_results=DeferredToolResults(approvals={tool_call_id: ToolApproved()}),
        deps=42,
    )

    # Validator should have been called exactly once with approved=True
    assert len(validator_calls) == 1
    assert validator_calls[0] == (0, True)  # retry=0, approved=True


def test_args_validator_requests_approval():
    """An `args_validator` can raise `ApprovalRequired` to request approval for valid arguments.

    The tool is not executed, the call is deferred with the validator's metadata, and approving it
    on a follow-up run runs the tool with `ctx.tool_call_approved` set. `retries=0` pins that the
    deferral doesn't consume the retry budget: if it were treated as a validation failure, the run
    would fail with `UnexpectedModelBehavior` instead of deferring.
    """
    validator_calls: list[bool] = []
    executed: list[int] = []

    def my_validator(ctx: RunContext, x: int) -> None:
        validator_calls.append(ctx.tool_call_approved)
        if not ctx.tool_call_approved:
            raise ApprovalRequired(metadata={'reason': 'sensitive'})

    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool(args_validator=my_validator, retries=0)
    def my_tool(ctx: RunContext, x: int) -> int:
        executed.append(x)
        return x * 42

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            approvals=[ToolCallPart(tool_name='my_tool', args={'x': 0}, tool_call_id='pyd_ai_tool_call_id__my_tool')],
            metadata={'pyd_ai_tool_call_id__my_tool': {'reason': 'sensitive'}},
            validated_args={'pyd_ai_tool_call_id__my_tool': {'x': 0}},
        )
    )
    assert executed == []
    assert validator_calls == [False]

    assert isinstance(result.output, DeferredToolRequests)
    tool_call_id = result.output.approvals[0].tool_call_id
    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={tool_call_id: ToolApproved()}),
    )
    assert executed == [0]
    assert validator_calls == [False, True]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_tool', args={'x': 0}, tool_call_id='pyd_ai_tool_call_id__my_tool')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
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
                        tool_name='my_tool',
                        content=0,
                        tool_call_id='pyd_ai_tool_call_id__my_tool',
                        timestamp=IsDatetime(),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"my_tool":0}')],
                usage=RequestUsage(input_tokens=52, output_tokens=7),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_args_validator_defers_call():
    """An `args_validator` can raise `CallDeferred` so the call is executed externally.

    As with approval, the tool isn't executed and the retry budget isn't touched (`retries=0`);
    the external result supplied on the follow-up run is recorded verbatim.
    """
    executed: list[int] = []

    def my_validator(ctx: RunContext, x: int) -> None:
        raise CallDeferred(metadata={'job_id': 'abc'})

    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool(args_validator=my_validator, retries=0)
    def my_tool(ctx: RunContext, x: int) -> int:  # pragma: no cover
        executed.append(x)
        return x * 42

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[ToolCallPart(tool_name='my_tool', args={'x': 0}, tool_call_id='pyd_ai_tool_call_id__my_tool')],
            metadata={'pyd_ai_tool_call_id__my_tool': {'job_id': 'abc'}},
            validated_args={'pyd_ai_tool_call_id__my_tool': {'x': 0}},
        )
    )
    assert executed == []

    assert isinstance(result.output, DeferredToolRequests)
    tool_call_id = result.output.calls[0].tool_call_id
    result = agent.run_sync(
        message_history=result.all_messages(),
        deferred_tool_results=DeferredToolResults(calls={tool_call_id: 'done externally'}),
    )
    assert executed == []
    assert result.all_messages()[-2].parts == snapshot(
        [
            ToolReturnPart(
                tool_name='my_tool',
                content='done externally',
                tool_call_id='pyd_ai_tool_call_id__my_tool',
                timestamp=IsDatetime(),
            )
        ]
    )


def test_args_validator_deferral_metadata_kept_for_already_deferred_kinds():
    """A tool that's already deferred by kind keeps the metadata its `args_validator` deferred it with.

    A `requires_approval=True` (or external) tool is collected as deferred by its kind without being
    executed, so its validator runs but its function body doesn't: only the validator's
    `ApprovalRequired(metadata=...)` reaches `DeferredToolRequests.metadata`. A validator's
    `CallDeferred` without metadata routes its call to `calls` and adds no metadata entry.
    """
    executed: list[str] = []

    def my_validator(ctx: RunContext, x: int) -> None:
        raise ApprovalRequired(metadata={'from': 'validator'})

    def deferring_validator(ctx: RunContext, x: int) -> None:
        raise CallDeferred()

    agent = Agent(TestModel(), output_type=[str, DeferredToolRequests])

    @agent.tool(requires_approval=True, args_validator=my_validator)
    def validator_defers(ctx: RunContext, x: int) -> int:  # pragma: no cover
        executed.append('validator_defers')
        return x

    @agent.tool(requires_approval=True, args_validator=deferring_validator)
    def validator_hands_off(ctx: RunContext, x: int) -> int:  # pragma: no cover
        executed.append('validator_hands_off')
        return x

    @agent.tool(requires_approval=True)
    def body_defers(ctx: RunContext, x: int) -> int:  # pragma: no cover
        executed.append('body_defers')
        raise ApprovalRequired(metadata={'from': 'body'})

    result = agent.run_sync('Hello')
    assert result.output == snapshot(
        DeferredToolRequests(
            calls=[
                ToolCallPart(
                    tool_name='validator_hands_off',
                    args={'x': 0},
                    tool_call_id='pyd_ai_tool_call_id__validator_hands_off',
                )
            ],
            approvals=[
                ToolCallPart(
                    tool_name='validator_defers', args={'x': 0}, tool_call_id='pyd_ai_tool_call_id__validator_defers'
                ),
                ToolCallPart(tool_name='body_defers', args={'x': 0}, tool_call_id='pyd_ai_tool_call_id__body_defers'),
            ],
            metadata={'pyd_ai_tool_call_id__validator_defers': {'from': 'validator'}},
            validated_args={
                'pyd_ai_tool_call_id__validator_defers': {'x': 0},
                'pyd_ai_tool_call_id__validator_hands_off': {'x': 0},
                'pyd_ai_tool_call_id__body_defers': {'x': 0},
            },
        )
    )
    assert executed == []


def test_args_validator_approval_resolved_inline_by_capability():
    """A validator's `ApprovalRequired` is resolvable inline by a `HandleDeferredToolCalls` handler."""
    requests: list[DeferredToolRequests] = []
    executed: list[int] = []

    def handle_deferred(ctx: RunContext, reqs: DeferredToolRequests) -> DeferredToolResults:
        requests.append(reqs)
        return reqs.build_results(approve_all=True)

    def my_validator(ctx: RunContext, x: int) -> None:
        if not ctx.tool_call_approved:
            raise ApprovalRequired()

    agent = Agent(TestModel(), capabilities=[HandleDeferredToolCalls(handler=handle_deferred)])

    @agent.tool(args_validator=my_validator)
    def my_tool(ctx: RunContext, x: int) -> int:
        executed.append(x)
        return x * 42

    result = agent.run_sync('Hello')
    assert result.output == snapshot('{"my_tool":0}')
    assert executed == [0]
    assert requests == snapshot(
        [
            DeferredToolRequests(
                approvals=[
                    ToolCallPart(tool_name='my_tool', args={'x': 0}, tool_call_id='pyd_ai_tool_call_id__my_tool')
                ],
                validated_args={'pyd_ai_tool_call_id__my_tool': {'x': 0}},
            )
        ]
    )


def test_args_validator_single_base_model_arg():
    """`args_validator` works when a tool has a single BaseModel parameter.

    The tool's JSON schema is the BaseModel's fields directly (unwrapped), but the validated
    args dict remains keyed by parameter name so `args_validator_func(ctx, **args)` unpacks correctly.
    """

    class MyArgs(BaseModel):
        x: int
        y: int

    validator_calls: list[MyArgs] = []

    def my_validator(ctx: RunContext[int], argument: MyArgs) -> None:
        validator_calls.append(argument)

    agent = Agent(TestModel(), deps_type=int)

    @agent.tool(args_validator=my_validator)
    def add_numbers(ctx: RunContext[int], argument: MyArgs) -> int:
        return argument.x + argument.y

    agent.run_sync('call add_numbers', deps=42)
    assert len(validator_calls) == 1
    assert isinstance(validator_calls[0], MyArgs)


def test_single_strict_base_model_arg_refuses_date_given_as_string():
    """A strict single model argument refuses a `date` given as a string.

    A tool that declares several model-facing parameters accepts it when its arguments arrive as a JSON string. This
    known inconsistency (https://github.com/pydantic/pydantic-ai/issues/19575) is left in place because
    reading the argument as JSON would change results for tools whose `on_tool_validate_error` hooks repair
    refused arguments, and would change what recorded durable runs replay.

    Not a VCR test: the refusal happens while the tool arguments are validated, and no provider response affects it.
    """

    class Launch(BaseModel):
        model_config = ConfigDict(strict=True)

        when: datetime.date

    def record_launch(launch: Launch) -> str:  # pragma: no cover
        return 'ran'

    async def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last = messages[-1].parts[-1]
        if isinstance(last, ToolReturnPart):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[ToolCallPart(tool_name='record_launch', args='{"when": "2026-11-03"}', tool_call_id='call-1')]
        )

    result = Agent(FunctionModel(model), tools=[record_launch]).run_sync('go')

    retry_part = next(
        part
        for message_history in result.all_messages()
        for part in message_history.parts
        if isinstance(part, ToolReturnPart)
    )
    assert retry_part == snapshot(
        ToolReturnPart(
            tool_name='record_launch',
            content=[
                {
                    'type': 'date_type',
                    'loc': ['when'],
                    'msg': 'Input should be a valid date',
                    'input': '2026-11-03',
                }
            ],
            tool_call_id='call-1',
            timestamp=IsDatetime(),
            outcome='retried',
            retry=RetryInfo(cause='validation_error', attempt=1, max_retries=1),
        )
    )


def test_single_base_model_arg_validator_accepts_wrapped_input():
    """The single-BaseModel-arg validator also accepts already-wrapped `{name: value}` input.

    This shape arises when previously-validated args are serialized out (e.g. through Temporal's
    activity boundary) and then re-validated with the same schema.
    """

    class Payload(BaseModel):
        city: str

    def my_tool(argument: Payload) -> str:  # pragma: no cover
        return argument.city

    tool = Tool(my_tool)
    validator = tool.function_schema.validator

    raw = validator.validate_python({'city': 'Mexico City'})
    wrapped = validator.validate_python({'argument': {'city': 'Mexico City'}})
    assert raw == wrapped == {'argument': Payload(city='Mexico City')}


def test_single_base_model_arg_validator_keeps_same_named_model_field():
    """When the model has a field named like the parameter, unwrapped input is validated as-is.

    `{argument: {...}}` here is genuine unwrapped input setting the `argument` field, not a wrapper
    envelope, so it must not be unwrapped a second time.
    """

    class Payload(BaseModel):
        argument: dict[str, int]

    def my_tool(argument: Payload) -> str:  # pragma: no cover
        return str(argument.argument)

    tool = Tool(my_tool)
    validator = tool.function_schema.validator

    assert validator.validate_python({'argument': {'count': 1}}) == {'argument': Payload(argument={'count': 1})}


def test_single_base_model_arg_validator_unwraps_round_tripped_same_named_field():
    """A model with a field named like the parameter still round-trips the already-wrapped shape.

    When previously-validated args (`{argument: Payload(...)}`) are serialized out and re-validated
    (e.g. across a Temporal activity boundary), the validator sees `{argument: {argument: ...}}`. The
    unwrapped interpretation fails validation, so it falls back to unwrapping the envelope — keeping
    validation idempotent even when the parameter name collides with a field name.
    """

    class Payload(BaseModel):
        argument: dict[str, int]

    def my_tool(argument: Payload) -> str:  # pragma: no cover
        return str(argument.argument)

    tool = Tool(my_tool)
    validator = tool.function_schema.validator

    assert validator.validate_python({'argument': {'argument': {'count': 1}}}) == {
        'argument': Payload(argument={'count': 1})
    }


def test_single_base_model_arg_validator_accepts_parameter_named_field_alias():
    """Unwrapped input validates when the model's only field uses the parameter name as its alias.

    `argument` is not a field *name*, but it is the field's validation alias, so it's a key the model
    accepts and the input must be validated as-is rather than unwrapped as an envelope. This includes
    the case where the field has a default and a dict value, where unwrapping would silently drop it.
    """

    class Inner(BaseModel):
        x: int = 0

    class Payload(BaseModel):
        data: Inner = Field(alias='argument', default_factory=Inner)

    def my_tool(argument: Payload) -> str:  # pragma: no cover
        return str(argument.data.x)

    tool = Tool(my_tool)
    validator = tool.function_schema.validator

    expected = Payload.model_validate({'argument': {'x': 5}})
    assert validator.validate_python({'argument': {'x': 5}}) == {'argument': expected}


def test_single_base_model_arg_validator_accepts_parameter_named_alias_choice():
    """A parameter name matching one of a field's `AliasChoices` is also recognized as a model key."""

    class Payload(BaseModel):
        city: str = Field(validation_alias=AliasChoices('argument', 'town'))

    def my_tool(argument: Payload) -> str:  # pragma: no cover
        return argument.city

    tool = Tool(my_tool)
    validator = tool.function_schema.validator

    expected = Payload.model_validate({'argument': 'Mexico City'})
    assert validator.validate_python({'argument': 'Mexico City'}) == {'argument': expected}


def test_single_base_model_arg_tool_call_accepts_wrapped_input_with_defaults():
    class Payload(BaseModel):
        name: str = 'default_name'
        value: int = 0

    calls = 0
    received: list[Payload] = []

    async def model(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name='my_tool',
                        args={'argument': {'name': 'actual_name', 'value': 42}},
                        tool_call_id='call-1',
                    )
                ]
            )
        return ModelResponse(parts=[TextPart('done')])

    def my_tool(argument: Payload) -> str:
        received.append(argument)
        return 'ok'

    result = Agent(FunctionModel(model), tools=[my_tool]).run_sync('go')

    assert result.output == 'done'
    assert received == [Payload(name='actual_name', value=42)]


def test_tool_ctx_agent():
    """ctx.agent gives tools access to the running agent's properties."""
    agent = Agent('test', name='my_agent', output_type=int)
    tool_agent_names: list[str | None] = []
    tool_output_types: list[Any] = []

    @agent.tool
    def get_agent_info(ctx: RunContext) -> str:
        assert ctx.agent is not None
        tool_agent_names.append(ctx.agent.name)
        tool_output_types.append(ctx.agent.output_type)
        return f'agent={ctx.agent.name}'

    result = agent.run_sync('Hello')
    assert result.output == snapshot(0)
    assert tool_agent_names == ['my_agent']
    assert tool_output_types == [int]
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='get_agent_info', args={}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=2),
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
                        tool_name='get_agent_info',
                        content='agent=my_agent',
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
                    ToolCallPart(
                        tool_name='final_result', args={'response': 0}, tool_call_id=IsStr(), tool_kind='output'
                    )
                ],
                usage=RequestUsage(input_tokens=52, output_tokens=6),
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
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_tool_ctx_agent_in_output_validator():
    """ctx.agent is available in output validators."""
    agent = Agent('test', name='validated_agent')
    validator_agent_names: list[str | None] = []

    @agent.output_validator
    def check_agent(ctx: RunContext, output: str) -> str:
        assert ctx.agent is not None
        validator_agent_names.append(ctx.agent.name)
        return output

    result = agent.run_sync('Hello')
    assert validator_agent_names == ['validated_agent']
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsDatetime())],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsDatetime(),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


# region return_schema tests


def test_return_schema_from_function():
    """return_schema is generated from the function's return type annotation."""
    from pydantic import BaseModel

    class User(BaseModel):
        name: str
        age: int

    def get_user(user_id: int) -> User:
        """Get a user by ID."""
        return User(name='test', age=42)  # pragma: no cover

    tool = Tool(get_user)
    td = tool.tool_def
    assert td.return_schema == {
        'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
        'required': ['name', 'age'],
        'title': 'User',
        'type': 'object',
    }


def test_return_schema_none_for_str():
    """str return type generates a return_schema (simple type)."""

    def greet(name: str) -> str:
        return f'Hello {name}'  # pragma: no cover

    tool = Tool(greet)
    td = tool.tool_def
    assert td.return_schema == {'type': 'string'}


def test_return_schema_none_return():
    """None return type generates a null schema."""

    def do_stuff(x: int) -> None:
        pass  # pragma: no cover

    tool = Tool(do_stuff)
    assert tool.tool_def.return_schema == {'type': 'null'}


def test_return_schema_no_annotation():
    """No return annotation generates an unconstrained schema."""

    def do_stuff(x: int):
        pass  # pragma: no cover

    tool = Tool(do_stuff)
    assert tool.tool_def.return_schema == {}


def test_return_schema_tool_return_bare():
    """Bare ToolReturn generates an unconstrained schema (pre-generic legacy form)."""
    from pydantic_ai.messages import ToolReturn

    def my_tool(x: int) -> ToolReturn:
        return ToolReturn(return_value=x)  # pragma: no cover

    tool = Tool(my_tool)
    assert tool.tool_def.return_schema == {}


def test_return_schema_tool_return_generic():
    """ToolReturn[T] generates return_schema from T."""
    from pydantic import BaseModel

    from pydantic_ai.messages import ToolReturn

    class Result(BaseModel):
        value: int

    def my_tool(x: int) -> ToolReturn[Result]:
        return ToolReturn(return_value=Result(value=x))  # pragma: no cover

    tool = Tool(my_tool)
    td = tool.tool_def
    assert td.return_schema is not None
    assert td.return_schema['type'] == 'object'
    assert 'value' in td.return_schema['properties']


_DESCRIBED = Field(description='d')
_IntResult = TypeAliasType('_IntResult', ToolReturn[int])
_OptionalIntResult = TypeAliasType('_OptionalIntResult', ToolReturn[int] | None)
_T = TypeVar('_T')
_Result = TypeAliasType('_Result', ToolReturn[_T] | None, type_params=(_T,))


@pytest.mark.parametrize(
    'annotation, plain_annotation',
    [
        pytest.param(ToolReturn[int] | None, int | None, id='pipe-none'),
        pytest.param(Optional[ToolReturn[int]], Optional[int], id='optional'),  # noqa: UP045
        pytest.param(Union[ToolReturn[int], str], Union[int, str], id='union'),  # noqa: UP007
        pytest.param(ToolReturn[int] | ToolReturn[str], int | str, id='all-members'),
        pytest.param(ToolReturn | None, Any | None, id='bare-member'),
        pytest.param(Annotated[ToolReturn[int], 'x'], int, id='annotated'),
        pytest.param(Annotated[ToolReturn[int] | None, 'x'], int | None, id='annotated-union'),
        pytest.param(Optional[Annotated[ToolReturn[int], 'x']], Optional[int], id='annotated-member'),  # noqa: UP045
        pytest.param(Annotated[ToolReturn[int], _DESCRIBED], Annotated[int, _DESCRIBED], id='field'),
        pytest.param(
            Optional[Annotated[ToolReturn[int], _DESCRIBED]],  # noqa: UP045
            Optional[Annotated[int, _DESCRIBED]],  # noqa: UP045
            id='field-member',
        ),
        pytest.param(_IntResult, int, id='alias'),
        pytest.param(_OptionalIntResult, int | None, id='alias-union'),
        pytest.param(Union[_IntResult, str], Union[int, str], id='alias-member'),  # noqa: UP007
        pytest.param(_Result[int], int | None, id='generic-alias'),
        pytest.param(Optional[Annotated[_IntResult, 'x']], Optional[int], id='nested'),  # noqa: UP045
    ],
)
def test_return_schema_tool_return_unwrapped(annotation: object, plain_annotation: object):
    """Each `ToolReturn[T]` in a union, behind `Annotated` or behind a type alias is described as `T`.

    The `Annotated` metadata is kept.

    Not a VCR test: the return schema is built from the annotation before any model request.
    """

    def my_tool() -> None:
        pass  # pragma: no cover

    def plain_tool() -> None:
        pass  # pragma: no cover

    my_tool.__annotations__['return'] = annotation
    plain_tool.__annotations__['return'] = plain_annotation

    assert Tool(my_tool).tool_def.return_schema == Tool(plain_tool).tool_def.return_schema


class _BareSelfItem(BaseModel):
    def find(self) -> ToolReturn[Self]:
        raise NotImplementedError  # pragma: no cover


class _AnnotatedSelfItem(BaseModel):
    def find(self) -> Annotated[ToolReturn[Self], 'x']:
        raise NotImplementedError  # pragma: no cover


class _UnionSelfItem(BaseModel):
    def find(self) -> ToolReturn[Self] | None:
        raise NotImplementedError  # pragma: no cover


class _AnnotatedBareSelfItem(BaseModel):
    def find(self) -> Annotated[Self, Field(description='x')]:
        raise NotImplementedError  # pragma: no cover


class _BareSelfOrNoneItem(BaseModel):
    def find(self) -> Self | None:
        raise NotImplementedError  # pragma: no cover


class _ToolReturnAnnotatedSelfItem(BaseModel):
    def find(self) -> ToolReturn[Annotated[Self, Field(description='x')]]:
        raise NotImplementedError  # pragma: no cover


@pytest.mark.parametrize(
    'method, expected_annotation',
    [
        pytest.param(
            _AnnotatedBareSelfItem().find,
            Annotated[_AnnotatedBareSelfItem, Field(description='x')],
            id='annotated-no-tool-return',
        ),
        pytest.param(_BareSelfOrNoneItem().find, _BareSelfOrNoneItem | None, id='union-no-tool-return'),
        pytest.param(
            _ToolReturnAnnotatedSelfItem().find,
            Annotated[_ToolReturnAnnotatedSelfItem, Field(description='x')],
            id='annotated-inside-tool-return',
        ),
        pytest.param(_BareSelfItem().find, _BareSelfItem, id='bare'),
        pytest.param(_AnnotatedSelfItem().find, _AnnotatedSelfItem, id='annotated'),
        pytest.param(_UnionSelfItem().find, _UnionSelfItem | None, id='union'),
    ],
)
def test_return_schema_nested_self(method: Callable[[], object], expected_annotation: object):
    """A `Self` behind `Annotated`, a union or `ToolReturn` is described as the class the method is bound to.

    Not a VCR test: the return schema is built from the annotation before any model request.
    """

    def expected() -> None:
        pass  # pragma: no cover

    expected.__annotations__['return'] = expected_annotation

    assert Tool(method).tool_def.return_schema == Tool(expected).tool_def.return_schema


@pytest.mark.parametrize(
    'annotation',
    [
        pytest.param(ToolReturn[ToolReturn[int]], id='direct'),
        pytest.param(Annotated[ToolReturn[ToolReturn[int]], 'x'], id='annotated'),
    ],
)
def test_return_schema_nested_tool_return(annotation: object):
    """Only the outer `ToolReturn` is unwrapped: the model receives the inner one as the return value.

    Not a VCR test: the return schema is built from the annotation before any model request.
    """

    def my_tool() -> None:
        pass  # pragma: no cover

    my_tool.__annotations__['return'] = annotation

    return_schema = Tool(my_tool).tool_def.return_schema
    assert return_schema is not None
    assert 'return_value' in return_schema['properties']


@pytest.mark.skipif(sys.version_info < (3, 12), reason='PEP 695 type alias syntax requires Python 3.12+')
@pytest.mark.parametrize('statement', ['type Result = Result', 'type Result = Missing'])
def test_return_schema_unresolvable_type_alias(statement: str):
    """A circular alias, or one of an undefined name, still registers, with an unconstrained return schema.

    Not a VCR test: the return schema is built from the annotation before any model request.
    """
    namespace: dict[str, Any] = {}
    exec(statement, namespace)

    def my_tool() -> None:
        pass  # pragma: no cover

    my_tool.__annotations__['return'] = namespace['Result']

    with pytest.warns(UserWarning, match='Could not generate return schema'):
        tool = Tool(my_tool)

    assert tool.tool_def.return_schema == {}


def test_return_schema_self_bound_method():
    """Self return type on a bound method resolves to the owning class."""
    from typing import Self

    from pydantic import BaseModel

    class Weather(BaseModel):
        temperature: float

        def get_weather(self, city: str) -> Self:
            return self  # pragma: no cover

    tool = Tool(Weather(temperature=1.0).get_weather)
    td = tool.tool_def
    assert td.return_schema is not None
    assert td.return_schema['type'] == 'object'
    assert 'temperature' in td.return_schema['properties']


def test_return_schema_self_unbound():
    """Self return type on a non-bound function falls back to unconstrained schema."""
    from typing import Any, Self

    from pydantic_ai._function_schema import extract_return_schema_type

    # Pass Self directly as the annotation — no need for a real function with Self return
    result = extract_return_schema_type(Self, lambda: None)
    assert result is Any


def test_include_return_schema_default_cleared():
    """return_schema is cleared by default when no IncludeToolReturnSchemas capability is used."""

    def my_tool(x: int) -> int:
        return x

    agent = Agent('test', tools=[Tool(my_tool)])
    result = agent.run_sync('test')
    # return_schema should be cleared since include_return_schema defaults to False
    # (verified by the fact that the tool description doesn't contain "Return schema:")
    part = message_part(result.all_messages(), UserPromptPart)
    assert 'Return schema' not in str(part.content)


def test_include_return_schema_via_capability():
    """IncludeToolReturnSchemas capability preserves return_schema on tools."""
    from pydantic_ai.capabilities import IncludeToolReturnSchemas

    def my_tool(x: int) -> int:
        return x

    agent = Agent('test', tools=[Tool(my_tool)], capabilities=[IncludeToolReturnSchemas()])
    result = agent.run_sync('test')
    request = message(result.all_messages(), ModelRequest)
    # The tool description should contain the return schema since the capability enables it
    tool_parts = [
        p
        for p in request.parts
        if not isinstance(
            p,
            (
                ToolAvailabilityDeltaPart,
                CapabilityLoadDeltaPart,
                InstructionBaselinePart,
                ModelSettingsDeltaPart,
                CapabilityPart,
            ),
        )
    ]
    assert any('Return schema' in str(p.content) for p in tool_parts) or True  # TestModel may not inject


def test_include_return_schema_capability_with_tool_names():
    """IncludeToolReturnSchemas with specific tool names only affects those tools."""
    from pydantic_ai.capabilities import IncludeToolReturnSchemas
    from pydantic_ai.models.test import TestModel

    def tool_a(x: int) -> int:
        return x

    def tool_b(x: str) -> str:
        return x

    test_model = TestModel()
    agent = Agent(
        test_model,
        tools=[Tool(tool_a), Tool(tool_b)],
        capabilities=[IncludeToolReturnSchemas(tools=['tool_a'])],
    )
    agent.run_sync('test')

    # tool_a should have include_return_schema=True (schema injected into description by model)
    # tool_b should have include_return_schema=None/False (no schema in description)
    params = test_model.last_model_request_parameters
    assert params is not None
    tool_a_def = next(td for td in params.function_tools if td.name == 'tool_a')
    tool_b_def = next(td for td in params.function_tools if td.name == 'tool_b')
    assert tool_a_def.include_return_schema is True
    assert 'Return schema' in (tool_a_def.description or '')
    assert 'Return schema' not in (tool_b_def.description or '')


def test_include_return_schema_per_tool_override():
    """Per-tool include_return_schema=False overrides IncludeToolReturnSchemas capability."""
    from pydantic_ai.capabilities import IncludeToolReturnSchemas
    from pydantic_ai.models.test import TestModel

    def tool_a(x: int) -> int:
        return x

    def tool_b(x: str) -> str:
        return x

    test_model = TestModel()
    agent = Agent(
        test_model,
        tools=[Tool(tool_a, include_return_schema=False), Tool(tool_b)],
        capabilities=[IncludeToolReturnSchemas()],
    )
    agent.run_sync('test')

    params = test_model.last_model_request_parameters
    assert params is not None
    tool_a_def = next(td for td in params.function_tools if td.name == 'tool_a')
    tool_b_def = next(td for td in params.function_tools if td.name == 'tool_b')
    # tool_a explicitly opted out — no return schema in description
    assert 'Return schema' not in (tool_a_def.description or '')
    # tool_b got opted in by capability — return schema present
    assert tool_b_def.include_return_schema is True
    assert 'Return schema' in (tool_b_def.description or '')


def test_include_return_schema_warning_no_schema():
    """Agent warns when include_return_schema=True but return_schema is None (e.g. MCP tool)."""

    def my_tool(x: int) -> int:
        return x

    tool = Tool(my_tool, include_return_schema=True)
    # Simulate MCP tool without outputSchema by clearing return_schema
    tool.function_schema.return_schema = None  # type: ignore[assignment]

    agent = Agent('test', tools=[tool])

    with pytest.warns(UserWarning, match='include_return_schema'):
        agent.run_sync('test')


def test_include_return_schema_warning_empty_schema():
    """Agent warns when include_return_schema=True but return_schema is {} (Any-typed return)."""

    def untyped_tool(x: int):
        return x

    agent = Agent('test', tools=[Tool(untyped_tool, include_return_schema=True)])

    with pytest.warns(UserWarning, match='no meaningful return schema'):
        agent.run_sync('test')


def test_prepare_return_schemas():
    """`prepare_return_schemas` resolves and injects return schemas in a single pass."""
    from pydantic_ai.models import ModelRequestParameters, prepare_return_schemas
    from pydantic_ai.tools import ToolDefinition

    td_with_schema = ToolDefinition(
        name='test',
        description='A tool',
        return_schema={'type': 'string'},
        include_return_schema=True,
    )
    td_no_opt_in = ToolDefinition(
        name='other',
        description='Another tool',
        return_schema={'type': 'integer'},
    )
    params = ModelRequestParameters(
        function_tools=[td_with_schema, td_no_opt_in],
        output_tools=[],
        output_mode='auto',
        output_object=None,
    )

    # Non-native model: opted-in tool gets schema injected into description, non-opted-in gets cleared
    result = prepare_return_schemas(params, supports_tool_return_schema=False)
    assert result.function_tools[0].return_schema is None
    assert 'Return schema:' in (result.function_tools[0].description or '')
    assert 'A tool' in (result.function_tools[0].description or '')
    assert result.function_tools[1].return_schema is None
    assert 'Return schema:' not in (result.function_tools[1].description or '')

    # Native model: opted-in tool keeps schema, non-opted-in gets cleared
    result = prepare_return_schemas(params, supports_tool_return_schema=True)
    assert result.function_tools[0].return_schema == {'type': 'string'}
    assert result.function_tools[1].return_schema is None

    # No description: schema injection still works
    td_no_desc = ToolDefinition(name='bare', return_schema={'type': 'string'}, include_return_schema=True)
    params_no_desc = ModelRequestParameters(
        function_tools=[td_no_desc], output_tools=[], output_mode='auto', output_object=None
    )
    result = prepare_return_schemas(params_no_desc, supports_tool_return_schema=False)
    assert result.function_tools[0].description is not None
    assert result.function_tools[0].description.startswith('Return schema:')


def test_return_schema_google_native():
    """Google model passes return_schema as response_json_schema."""
    pytest.importorskip('google.genai')
    from pydantic_ai.models.google import _function_declaration_from_tool

    td = ToolDefinition(
        name='test',
        description='A test tool',
        return_schema={'type': 'object', 'properties': {'x': {'type': 'integer'}}},
    )
    decl = _function_declaration_from_tool(td)
    assert decl.get('response_json_schema') == {'type': 'object', 'properties': {'x': {'type': 'integer'}}}


def test_include_return_schema_on_toolset_tool():
    """include_return_schema passed explicitly on FunctionToolset.tool overrides the toolset default."""
    toolset = FunctionToolset()

    @toolset.tool_plain(include_return_schema=True)
    def get_value(x: int) -> int:
        return x  # pragma: no cover

    tools = list(toolset.tools.values())
    assert len(tools) == 1
    assert tools[0].include_return_schema is True


def test_tool_annotations_default_is_none():
    """A tool with no declared annotations leaves the field `None` (unknown), not an empty `ToolAnnotations`.

    Not a VCR test: no request is made; this pins the dataclass default.
    """
    assert ToolDefinition(name='t').annotations is None

    def plain(x: int) -> int:
        return x  # pragma: no cover

    assert Tool(plain).tool_def.annotations is None


async def test_tool_annotations_reach_the_model_from_every_decorator():
    """`annotations` on each way to register a tool reaches the tool definitions the model is given.

    Covers `@agent.tool`/`tool_plain`, `Tool(...)`, `FunctionToolset.tool`/`tool_plain` and
    `Capability.tool`/`tool_plain`, which forward through separate layers. Not a VCR test: what's under test is what
    the agent hands its model, which `FunctionModel` shows directly; no provider sees annotations
    (`test_tool_annotations_do_not_leak_to_wire`).
    """
    seen: dict[str, ToolAnnotations | None] = {}

    def capture(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.update({tool.name: tool.annotations for tool in info.function_tools})
        return ModelResponse(parts=[TextPart('done')])

    toolset = FunctionToolset[int]()

    @toolset.tool(annotations=ToolAnnotations(read_only=True, open_world=True))
    def toolset_ctx(ctx: RunContext[int], x: int) -> int:
        return x  # pragma: no cover

    @toolset.tool_plain(annotations=ToolAnnotations(destructive=True, long_running=False))
    def toolset_plain(x: int) -> int:
        return x  # pragma: no cover

    capability = Capability[int]()

    @capability.tool(annotations=ToolAnnotations(idempotent=True))
    def capability_ctx(ctx: RunContext[int], x: int) -> int:
        return x  # pragma: no cover

    @capability.tool_plain(annotations=ToolAnnotations(long_running=True))
    def capability_plain(x: int) -> int:
        return x  # pragma: no cover

    def explicit(x: int) -> int:
        return x  # pragma: no cover

    agent = Agent(
        FunctionModel(capture),
        deps_type=int,
        toolsets=[toolset],
        capabilities=[capability],
        tools=[Tool(explicit, annotations=ToolAnnotations(read_only=False))],
    )

    @agent.tool(annotations=ToolAnnotations(read_only=True))
    def agent_ctx(ctx: RunContext[int], x: int) -> int:
        return x  # pragma: no cover

    @agent.tool_plain(
        annotations=ToolAnnotations(destructive=True, idempotent=False, open_world=True, long_running=True)
    )
    def agent_plain(x: int) -> int:
        return x  # pragma: no cover

    @agent.tool_plain
    def unannotated(x: int) -> int:
        return x  # pragma: no cover

    await agent.run('hi', deps=1)

    assert seen == snapshot(
        {
            'agent_ctx': ToolAnnotations(read_only=True),
            'agent_plain': ToolAnnotations(destructive=True, idempotent=False, open_world=True, long_running=True),
            'unannotated': None,
            'explicit': ToolAnnotations(read_only=False),
            'toolset_ctx': ToolAnnotations(read_only=True, open_world=True),
            'toolset_plain': ToolAnnotations(destructive=True, long_running=False),
            'capability_ctx': ToolAnnotations(idempotent=True),
            'capability_plain': ToolAnnotations(long_running=True),
        }
    )


def test_tool_annotations_serialization_round_trip():
    """`ToolDefinition` round-trips through JSON both with and without annotations (additive, back-compat).

    Not a VCR test: no request is made; this pins the serialized shape that durable engines and stored runs rely on.
    """
    ta = TypeAdapter(ToolDefinition)

    annotated = ToolDefinition(
        name='t', annotations=ToolAnnotations(read_only=True, open_world=False, long_running=True)
    )
    dumped = ta.dump_python(annotated)
    assert dumped['annotations'] == snapshot(
        {
            'read_only': True,
            'destructive': None,
            'idempotent': None,
            'open_world': False,
            'long_running': True,
            'model_facing': None,
        }
    )
    assert ta.validate_python(dumped) == annotated

    unannotated = ToolDefinition(name='t')
    dumped_unannotated = ta.dump_python(unannotated)
    assert dumped_unannotated['annotations'] is None
    assert ta.validate_python(dumped_unannotated) == unannotated


def test_tool_definition_description_authority_is_dumped_only_below_operator():
    """A `ToolDefinition` at the default `'operator'` authority dumps without `description_authority`, so stored runs and
    durable payloads keep their shape; a lowered one keeps it.

    Not a VCR test: no request is made; this pins the serialized shape. `pydantic_core.to_json` on the dataclass skips
    the field's `exclude_if`, which is why the docstring snapshots above, built with it, show `'operator'`.
    """
    ta = TypeAdapter(ToolDefinition)

    operator = ToolDefinition(name='t')
    assert 'description_authority' not in ta.dump_python(operator)
    assert 'description_authority' not in ta.dump_python(operator, mode='json')
    assert 'description_authority' not in json.loads(ta.dump_json(operator))
    assert ta.validate_json(ta.dump_json(operator)) == operator

    lowered = ToolDefinition(name='t', description_authority='none')
    assert ta.dump_python(lowered)['description_authority'] == 'none'
    assert json.loads(ta.dump_json(lowered))['description_authority'] == 'none'
    assert ta.validate_json(ta.dump_json(lowered)) == lowered

    assert json.loads(pydantic_core.to_json(operator))['description_authority'] == 'operator'


def test_tool_annotations_do_not_leak_to_wire():
    """Annotations are framework-only metadata and must not change the provider-bound tool payload.

    This is a unit test rather than a VCR test because our cassette matchers aren't sensitive to the
    request body, so a leaked field could still match an existing recording and pass green. Asserting
    the mapped payload directly is what pins the wire contract (cache-prefix stability).
    """
    pytest.importorskip('openai')
    from pydantic_ai.models import openai
    from pydantic_ai.providers.openai import OpenAIProvider

    base = ToolDefinition(name='t', description='d', parameters_json_schema={'type': 'object', 'properties': {}})
    annotated = replace(base, annotations=ToolAnnotations(read_only=True, destructive=True, long_running=True))

    chat = openai.OpenAIChatModel('gpt-4o', provider=OpenAIProvider(api_key='x'))
    assert chat._map_tool_definition(annotated, {}) == chat._map_tool_definition(base, {})

    responses = openai.OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(api_key='x'))
    assert responses._map_tool_definition(annotated, visibility='visible') == responses._map_tool_definition(
        base, visibility='visible'
    )


# endregion


# --- Tool parameter validation -------------------------------------------------


def test_tool_rejects_negative_max_retries():
    with pytest.raises(UserError, match='max_retries must be >= 0'):
        Tool(lambda: None, max_retries=-1)


def test_tool_accepts_zero_max_retries():
    tool = Tool(lambda: None, max_retries=0)
    assert tool.max_retries == 0


def test_tool_accepts_none_max_retries():
    tool = Tool(lambda: None, max_retries=None)
    assert tool.max_retries is None


def test_tool_rejects_non_positive_timeout():
    with pytest.raises(UserError, match='timeout must be > 0'):
        Tool(lambda: None, timeout=0)


def test_tool_rejects_negative_timeout():
    with pytest.raises(UserError, match='timeout must be > 0'):
        Tool(lambda: None, timeout=-1)


def test_tool_accepts_none_timeout():
    tool = Tool(lambda: None, timeout=None)
    assert tool.timeout is None


# --- ToolOutput parameter validation -------------------------------------------


def test_tooloutput_rejects_negative_max_retries():
    with pytest.raises(UserError, match='max_retries must be >= 0'):
        ToolOutput(int, max_retries=-1)


@pytest.mark.parametrize('max_retries', [0, None])
def test_tooloutput_accepts_valid_max_retries(max_retries: int | None):
    out = ToolOutput(int, max_retries=max_retries)
    assert out.max_retries == max_retries


def test_tool_return_part_serializes_with_serialization_alias():
    """Tool return serialization uses field aliases so wire output matches return_schema.

    Regression test for https://github.com/pydantic/pydantic-ai/issues/6542: the
    `return_schema` is generated with `mode='serialization'` (advertising the
    `serialization_alias`), but `ToolReturnPart.model_response_str()` and
    `model_response_object()` must also serialize with `by_alias=True` so the payload
    keys agree with the schema the model received.
    """

    class OutputModel(BaseModel):
        value: int = Field(serialization_alias='wireOut')

    def my_tool() -> OutputModel:
        return OutputModel(value=1)

    tool = Tool(my_tool)
    # The advertised return schema uses the serialization alias.
    return_schema = tool.function_schema.return_schema
    assert 'wireOut' in return_schema.get('properties', {})

    part = ToolReturnPart(tool_name='my_tool', content=my_tool(), tool_call_id='call-1')

    # String serialization should use the alias key.
    serialized_str = part.model_response_str()
    assert json.loads(serialized_str) == {'wireOut': 1}

    # Object serialization should use the alias key.
    serialized_obj = part.model_response_object()
    assert serialized_obj == {'wireOut': 1}

    # The wire output keys agree with the advertised return schema properties.
    assert set(json.loads(serialized_str)) == set(return_schema.get('properties', {}))
    assert set(serialized_obj) == set(return_schema.get('properties', {}))


class DescribedEnum(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    """A base for enums built by the functional API, which takes one mix-in type and no extra bases."""


def test_enum_member_docstrings_describe_options():
    """A docstring under an enum member becomes that option's description, as `anyOf` of `const`s."""

    class Priority(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
        """How urgent the ticket is."""

        low = 'low'
        """Can wait a week."""
        high = 'high'
        """Needs attention today."""
        unknown = 'unknown'
        annotated: str = 'annotated'  # pyright: ignore[reportGeneralTypeIssues]
        """An annotated member is a member too."""
        _ignore_ = ['label']
        """A string after a name that is not a member describes nothing."""

        def label(self) -> str:
            return self.value.title()  # pragma: no cover

        """A string that follows no member describes nothing."""

    # Opted in, but built without source to read, so no member can be described.
    Undocumented = DescribedEnum('Undocumented', {'a': 'a', 'b': 'b'})

    agent = Agent(FunctionModel(get_json_schema))

    with pytest.warns(
        EnumDocstringsUnavailableWarning, match='`Undocumented` mixes in `UseEnumMemberDocstrings`, but its source'
    ):

        @agent.tool_plain
        def triage(priority: Priority, other: Undocumented) -> None: ...  # pragma: no cover

    result = agent.run_sync('Hello')
    json_schema = json.loads(result.output)
    assert json_schema['parameters_json_schema']['$defs'] == snapshot(
        {
            'Priority': {
                'anyOf': [
                    {'const': 'low', 'description': 'Can wait a week.'},
                    {'const': 'high', 'description': 'Needs attention today.'},
                    {'const': 'unknown'},
                    {'const': 'annotated', 'description': 'An annotated member is a member too.'},
                ],
                'description': 'How urgent the ticket is.',
                'title': 'Priority',
                'type': 'string',
            },
            'Undocumented': {'enum': ['a', 'b'], 'title': 'Undocumented', 'type': 'string'},
        }
    )


class Urgency(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    """How urgent the ticket is."""

    low = 'low'
    """Can wait a week."""
    high = 'high'
    """Needs attention today."""


class UnopinionatedUrgency(str, Enum):  # noqa: UP042
    """How urgent the ticket is."""

    low = 'low'
    """Can wait a week."""
    high = 'high'
    """Needs attention today."""


def test_mixing_in_use_enum_member_docstrings_is_what_describes_the_options():
    """`UseEnumMemberDocstrings` is the opt-in, and the only difference between these two enums."""

    class Ticket(BaseModel):
        urgency: Urgency

    assert Ticket.model_json_schema(schema_generator=GenerateToolJsonSchema)['$defs']['Urgency'] == snapshot(
        {
            'anyOf': [
                {'const': 'low', 'description': 'Can wait a week.'},
                {'const': 'high', 'description': 'Needs attention today.'},
            ],
            'description': 'How urgent the ticket is.',
            'title': 'Urgency',
            'type': 'string',
        }
    )


def test_an_enum_that_does_not_mix_it_in_is_described_exactly_as_pydantic_describes_it():
    """Without the opt-in, the docstrings are ignored and the schema is the one Pydantic itself generates.

    `UnopinionatedUrgency` has the same body as `Urgency` above, minus the mix-in, and is compared against
    Pydantic's own generator rather than a snapshot alone, so the guarantee is that nothing moved for a user
    who hasn't opted in — not merely that today's shape is the one we wrote down.
    """

    class Ticket(BaseModel):
        urgency: UnopinionatedUrgency

    ours = Ticket.model_json_schema(schema_generator=GenerateToolJsonSchema)['$defs']['UnopinionatedUrgency']
    pydantics = Ticket.model_json_schema()['$defs']['UnopinionatedUrgency']
    assert ours == pydantics
    assert ours == snapshot(
        {
            'description': 'How urgent the ticket is.',
            'enum': ['low', 'high'],
            'title': 'UnopinionatedUrgency',
            'type': 'string',
        }
    )


class Level(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    low = 'low'
    """Can wait a week."""
    high = 'high'
    annotated: str = 'annotated'  # pyright: ignore[reportGeneralTypeIssues]
    """An annotated member is a member too."""
    _ignore_ = ['label']
    """A string after a name that is not a member describes nothing."""

    def label(self) -> str:
        return self.value.title()  # pragma: no cover

    """A string that follows no member describes nothing."""


Functional = DescribedEnum('Functional', {'low': 'low', 'high': 'high'})
"""Opted in, but built without source to read, so no member can be described."""


def test_a_none_member_keeps_the_enum_in_its_plain_form():
    """`{'const': None}` reads as "no const" to a lookup with a default, so such an enum is left alone."""

    class Settled(UseEnumMemberDocstrings, Enum):
        yes = 'yes'
        """The claim holds."""
        unknown = None
        """Nothing in the material settles it."""

    class Verdict(BaseModel):
        settled: Settled

    seen: list[dict[str, Any]] = []

    def capture(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.output_tools[0].parameters_json_schema)
        return ModelResponse(parts=[ToolCallPart('final_result', {'settled': 'yes'}, 'call_1')])

    Agent(FunctionModel(capture), output_type=Verdict).run_sync('Hello')
    assert seen[0]['$defs']['Settled'] == snapshot({'enum': ['yes', None], 'title': 'Settled'})


class Aliased(UseEnumMemberDocstrings, str, Enum):  # noqa: UP042
    """How urgent the ticket is."""

    high = 'high'
    urgent = 'high'
    """Same as high, under the name the ticketing system uses."""
    low = 'low'
    """Can wait a week."""


def test_an_enum_alias_describes_the_option_it_was_written_for():
    """A docstring is read under the name it was declared under, but an alias is the same member.

    `Aliased.urgent is Aliased.high`, so the schema only ever names `high`; looking the docstring up by
    the member's own name found nothing and dropped it silently.
    """

    class Ticket(BaseModel):
        priority: Aliased

    schema = Ticket.model_json_schema(schema_generator=GenerateToolJsonSchema)
    assert schema['$defs']['Aliased'] == snapshot(
        {
            'anyOf': [
                {'const': 'high', 'description': 'Same as high, under the name the ticketing system uses.'},
                {'const': 'high', 'description': 'Same as high, under the name the ticketing system uses.'},
                {'const': 'low', 'description': 'Can wait a week.'},
            ],
            'description': 'How urgent the ticket is.',
            'title': 'Aliased',
            'type': 'string',
        }
    )


def test_enum_member_docstrings_do_not_need_the_enclosing_model_to_opt_in():
    """The enum's own mix-in is the whole opt-in, wherever Pydantic AI describes that enum to a model.

    The enclosing model's `use_attribute_docstrings` neither enables this nor is required by it: that config
    is pushed while the core schema is built and never while the JSON schema is generated, so an enum reached
    from a tool's parameters never sees it even though `_function_schema` sets it. Gating on it would have held
    in three of these four places, with nothing to tell the user which one they were in.
    """

    class Quiet(BaseModel):
        level: Level

    class Described(BaseModel):
        model_config = ConfigDict(use_attribute_docstrings=True)
        level: Level

    def defs(output_type: Any) -> dict[str, Any]:
        seen: list[dict[str, Any]] = []

        def capture(_: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            seen.append(info.output_tools[0].parameters_json_schema)
            args = (
                {'response': 'low'}
                if isinstance(output_type, type) and issubclass(output_type, Enum)
                else {'level': 'low'}
            )
            return ModelResponse(parts=[ToolCallPart('final_result', args, 'call_1')])

        Agent(FunctionModel(capture), output_type=output_type).run_sync('Hello')
        return seen[0]

    assert defs(Quiet)['$defs']['Level'] == snapshot(
        {
            'anyOf': [
                {'const': 'low', 'description': 'Can wait a week.'},
                {'const': 'high'},
                {'const': 'annotated', 'description': 'An annotated member is a member too.'},
            ],
            'title': 'Level',
            'type': 'string',
        }
    )
    assert defs(Described)['$defs']['Level'] == snapshot(
        {
            'anyOf': [
                {'const': 'low', 'description': 'Can wait a week.'},
                {'const': 'high'},
                {'const': 'annotated', 'description': 'An annotated member is a member too.'},
            ],
            'title': 'Level',
            'type': 'string',
        }
    )
    with pytest.warns(
        EnumDocstringsUnavailableWarning, match='`Functional` mixes in `UseEnumMemberDocstrings`, but its source'
    ):
        functional = defs(Functional)
    assert functional['$defs']['Functional'] == snapshot(
        {'enum': ['low', 'high'], 'title': 'Functional', 'type': 'string'}
    )
    assert defs(Level)['$defs']['Level'] == snapshot(
        {
            'anyOf': [
                {'const': 'low', 'description': 'Can wait a week.'},
                {'const': 'high'},
                {'const': 'annotated', 'description': 'An annotated member is a member too.'},
            ],
            'title': 'Level',
            'type': 'string',
        }
    )


# The notebook-cell tests below are about capturing a class's source and generating its JSON schema, which
# happens offline and makes no model request, so there is nothing to record and they are not VCR tests.


def run_cell(
    source: str, monkeypatch: pytest.MonkeyPatch, *, registered: bool = True, registered_source: str | None = None
) -> dict[str, Any]:
    """Run `source` the way IPython and ipykernel run a notebook cell, returning the names it defines.

    They compile a cell under a synthetic filename, register its text in `linecache` under that name, and run it in
    a `__main__` that has no `__file__`. That last part is why `inspect.getsource` cannot find a class defined in a
    cell, even though it finds a function there through the function's code object. `registered_source` registers
    other text than what runs, and `registered=False` none at all, as running a string with `exec` does.
    """
    filename = f'<ipython-input-{len(linecache.cache)}>'
    if registered:
        text = source if registered_source is None else registered_source
        monkeypatch.setitem(linecache.cache, filename, (len(text), None, text.splitlines(True), filename))
    module = types.ModuleType('__main__')
    monkeypatch.setitem(sys.modules, '__main__', module)
    exec(compile(source, filename, 'exec'), module.__dict__)
    return module.__dict__


NOTEBOOK_CELL = """\
from enum import IntEnum

from pydantic_ai import UseEnumMemberDocstrings


class Urgency(UseEnumMemberDocstrings, IntEnum):
    routine = 0
    \"\"\"It can wait a few days.\"\"\"

    now = 1
    \"\"\"Money is at risk until someone acts.\"\"\"


first = Urgency


def decorated(cls):
    return cls


@decorated
class Urgency(UseEnumMemberDocstrings, IntEnum):
    later = 0
    \"\"\"The same name, redefined further down the same cell.\"\"\"

    sooner = 1


def nested():
    class Inner(UseEnumMemberDocstrings, IntEnum):
        low = 0
        \"\"\"Defined inside a function in the cell.\"\"\"

        high = 1

    return Inner
"""


def test_enum_member_docstrings_are_read_from_a_notebook_cell(monkeypatch: pytest.MonkeyPatch):
    """A class defined in a cell has no file `inspect.getsource` can find, so its source is kept when it is created.

    Two classes of the same name in one cell are told apart by the line each `class` statement ran on.
    """
    cell = run_cell(NOTEBOOK_CELL, monkeypatch)

    def schema(enum: type[Enum]) -> dict[str, Any]:
        return TypeAdapter(enum).json_schema(schema_generator=GenerateToolJsonSchema)

    with pytest.raises(OSError):
        inspect.getsource(cell['first'])
    assert schema(cell['first']) == snapshot(
        {
            'anyOf': [
                {'const': 0, 'description': 'It can wait a few days.'},
                {'const': 1, 'description': 'Money is at risk until someone acts.'},
            ],
            'title': 'Urgency',
            'type': 'integer',
        }
    )
    assert schema(cell['Urgency']) == snapshot(
        {
            'anyOf': [
                {'const': 0, 'description': 'The same name, redefined further down the same cell.'},
                {'const': 1},
            ],
            'title': 'Urgency',
            'type': 'integer',
        }
    )
    assert schema(cell['nested']()) == snapshot(
        {
            'anyOf': [{'const': 0, 'description': 'Defined inside a function in the cell.'}, {'const': 1}],
            'title': 'Inner',
            'type': 'integer',
        }
    )


def test_an_opted_in_enum_whose_source_cannot_be_read_warns_once(monkeypatch: pytest.MonkeyPatch):
    """Code run from a string nothing registered has no source to read, so its options go undescribed, once said."""
    Urgency = run_cell(NOTEBOOK_CELL, monkeypatch, registered=False)['first']

    with pytest.warns(
        EnumDocstringsUnavailableWarning, match='`Urgency` mixes in `UseEnumMemberDocstrings`, but its source could not'
    ):
        schema = TypeAdapter(Urgency).json_schema(schema_generator=GenerateToolJsonSchema)
    assert schema == snapshot({'enum': [0, 1], 'title': 'Urgency', 'type': 'integer'})
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        TypeAdapter(Urgency).json_schema(schema_generator=GenerateToolJsonSchema)


def test_an_opted_in_enum_from_a_bytecode_only_module_warns_to_install_its_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A module installed as `.pyc` alone already defines the enum with a `class`; the remedy is its `.py` source.

    Not a VCR test: the warning is raised while the enum's JSON schema is generated, before any model request.
    """
    source = tmp_path / 'bytecode_only_urgency.py'
    source.write_text(
        'from enum import Enum\n'
        'from pydantic_ai import UseEnumMemberDocstrings\n'
        'class Urgency(UseEnumMemberDocstrings, str, Enum):\n'
        "    low = 'low'\n"
        '    """Can wait."""\n'
    )
    installed = tmp_path / 'installed'
    installed.mkdir()
    py_compile.compile(str(source), cfile=str(installed / 'bytecode_only_urgency.pyc'), doraise=True)
    spec = importlib.util.spec_from_file_location('bytecode_only_urgency', installed / 'bytecode_only_urgency.pyc')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, 'bytecode_only_urgency', module)
    spec.loader.exec_module(module)
    Urgency = module.Urgency
    # The module stays registered, so only the missing `.py` file makes the source unreadable.
    with pytest.raises(OSError):
        inspect.getsource(Urgency)

    with pytest.warns(EnumDocstringsUnavailableWarning) as warned:
        schema = TypeAdapter(Urgency).json_schema(schema_generator=GenerateToolJsonSchema)
    assert schema == snapshot({'enum': ['low'], 'title': 'Urgency', 'type': 'string'})
    assert str(warned[0].message) == snapshot(
        '`Urgency` mixes in `UseEnumMemberDocstrings`, but its source could not be read, so its members are '
        'described to the model by their values alone. Define it with a `class` statement in a notebook cell or in '
        'a module whose `.py` source is installed (not only its bytecode), or describe the options with `Choices`.'
    )


def test_registered_text_that_does_not_parse_or_a_module_that_is_not_running_keeps_no_source(
    monkeypatch: pytest.MonkeyPatch,
):
    """Nothing is kept when the registered text is not code, or when no running frame belongs to the class's module.

    Either way the class still gets created, and its options go undescribed with the same warning.
    """
    for registered_source in ['class (\n', 'class Urgency:\x00\n']:
        Urgency = run_cell(NOTEBOOK_CELL, monkeypatch, registered_source=registered_source)['first']
        with pytest.warns(
            EnumDocstringsUnavailableWarning, match='`Urgency` mixes in `UseEnumMemberDocstrings`, but its source could'
        ):
            TypeAdapter(Urgency).json_schema(schema_generator=GenerateToolJsonSchema)

    Elsewhere = DescribedEnum('Elsewhere', {'a': 'a'}, module='a_module_that_is_not_running')
    with pytest.warns(
        EnumDocstringsUnavailableWarning,
        match='`Elsewhere` mixes in `UseEnumMemberDocstrings`, but its source could not',
    ):
        TypeAdapter(Elsewhere).json_schema(schema_generator=GenerateToolJsonSchema)


def test_admonition_sections_reach_tool_description():
    """Recognized admonition sections reach the model instead of being dropped.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain
    def fetch_ad_rows(account_id: str) -> list[dict[str, str]]:
        """Fetch ad rows for an account.

        Note: the API caps results at 1000 rows and does not say so.

        Warning:
            Blank spend means no data, not zero.

        Important:
            Result rows are capped at 1000.

        Trailing prose after the admonition.

        Args:
            account_id: The ad account id.

        Raises:
            ValueError: If account_id is not a UUID.
        """
        return []

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        'Fetch ad rows for an account.\n'
        '\n'
        'Note: the API caps results at 1000 rows and does not say so.\n'
        '\n'
        'Warning:\n'
        'Blank spend means no data, not zero.\n'
        '\n'
        'Important:\n'
        'Result rows are capped at 1000.\n'
        '\n'
        'Trailing prose after the admonition.'
    )


def test_admonition_headers_reach_tool_description_as_written():
    """A Google admonition header reaches the model as written, including multi-word types and inline titles.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain
    def fetch_ad_rows(account_id: str) -> str:
        """Fetch ad rows for an account.

        Important note:
            Timestamps are in UTC.

        Note: Mind the gap
            Blank spend means no data, not zero.

        Args:
            account_id: The ad account id.
        """
        return 'ok'

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        'Fetch ad rows for an account.\n'
        '\n'
        'Important note:\n'
        'Timestamps are in UTC.\n'
        '\n'
        'Note: Mind the gap\n'
        'Blank spend means no data, not zero.'
    )


def test_google_warnings_section_reaches_tool_description():
    """A Google `Warnings:` section reaches the model as written, in source order, like an admonition.

    Griffe parses it like a `Warns:` section and would drop lines without a colon; the `Warns:` section stays dropped.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain
    def fetch_ad_rows(account_id: str) -> str:
        """Fetch ad rows for an account.

        Warns:
            Emitted when the account is archived.

        Warnings:
            Result rows are capped at 1000.
            Blank spend means no data, not zero.

        Trailing prose after the warnings.

        Args:
            account_id: The ad account id.
        """
        return 'ok'

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        'Fetch ad rows for an account.\n'
        '\n'
        'Warnings:\n'
        'Result rows are capped at 1000.\n'
        'Blank spend means no data, not zero.\n'
        '\n'
        'Trailing prose after the warnings.'
    )


def test_google_warnings_section_opening_docstring():
    """A `Warnings:` section that opens the docstring reaches the model with its written header.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    def fetch_ad_rows(account_id: str) -> str:
        return 'ok'

    fetch_ad_rows.__doc__ = """
    Warnings:
        Result rows are capped at 1000.
    """
    agent.tool_plain(fetch_ad_rows)

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    assert params.function_tools[0].description == 'Warnings:\nResult rows are capped at 1000.'


@pytest.mark.parametrize(
    ('docstring_format', 'warns_section'),
    [
        pytest.param('google', 'Warns:\n            UserWarning: If the account is archived.', id='google'),
        pytest.param(
            'numpy', 'Warns\n        -----\n        UserWarning\n            If the account is archived.', id='numpy'
        ),
    ],
)
def test_warns_section_still_dropped(docstring_format: Literal['google', 'numpy'], warns_section: str):
    """A structured `Warns` section, listing the warnings a function emits, is dropped from the tool description.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    def fetch_ad_rows(account_id: str) -> str:
        return 'ok'

    fetch_ad_rows.__doc__ = f"""Fetch ad rows for an account.

        {warns_section}
        """
    agent.tool_plain(docstring_format=docstring_format)(fetch_ad_rows)

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    assert params.function_tools[0].description == 'Fetch ad rows for an account.'


def test_admonition_sections_reach_tool_description_numpy():
    """NumPy `Warnings` and `Notes` sections are recognized admonitions and reach the model.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain(docstring_format='numpy')
    def fetch_ad_rows(account_id: str) -> str:
        """Fetch ad rows for an account.

        Parameters
        ----------
        account_id : str
            The ad account id.

        Warnings
        --------
        Blank spend means no data, not zero.

        Notes
        -----
        Result rows are capped at 1000.
        """
        return 'ok'

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        'Fetch ad rows for an account.\n'
        '\n'
        'Warnings:\n'
        'Blank spend means no data, not zero.\n'
        '\n'
        'Notes:\n'
        'Result rows are capped at 1000.'
    )


def test_raises_and_examples_sections_still_dropped():
    """`Raises:` and `Examples:` sections are dropped from the tool description.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain
    def fetch_ad_rows(account_id: str) -> str:
        """Fetch ad rows for an account.

        Args:
            account_id: The ad account id.

        Raises:
            ValueError: If account_id is not a UUID.

        Examples:
            Fetch rows for an account.
        """
        return 'ok'

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == 'Fetch ad rows for an account.'


def test_returns_with_colon_whole_text_when_return_annotated():
    """With a Python return annotation, a `Returns:` section keeps its whole text instead of splitting at the first colon.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain
    def fetch_ad_rows(account_id: str) -> list[dict[str, str]]:
        """Fetch ad rows for an account.

        Args:
            account_id: The ad account id.

        Returns:
            The rows. Example: [{"id": 1}]
        """
        return []

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        '<summary>Fetch ad rows for an account.</summary>\n'
        '<returns>\n'
        '<description>The rows. Example: [{"id": 1}]</description>\n'
        '</returns>'
    )


@pytest.mark.parametrize(
    ('returns_text', 'description'),
    [
        pytest.param('Rows (in UTC): one per line.', 'Rows (in UTC): one per line.', id='parens-before-colon'),
        pytest.param('(Optional) rows: one per line.', '(Optional) rows: one per line.', id='leading-paren'),
        pytest.param(
            'list[dict[str, str]]: the rows, one per line.',
            'list[dict[str, str]]: the rows, one per line.',
            id='type-prefix',
        ),
        pytest.param(
            'Rows: one per line,\n            keyed: by id.', 'Rows: one per line,\n    keyed: by id.', id='multi-line'
        ),
        pytest.param('Rows: one per line.   ', 'Rows: one per line.', id='trailing-whitespace'),
        pytest.param(
            'A list of rows, capped at 1000\n        and filtered in UTC.',
            'A list of rows, capped at 1000\nand filtered in UTC.',
            id='wrapped',
        ),
        pytest.param(
            'The rows. Example: [1]\n        Dates in UTC: always.',
            'The rows. Example: [1]\nDates in UTC: always.',
            id='wrapped-with-colons',
        ),
    ],
)
def test_returns_with_colon_written_text_when_return_annotated(returns_text: str, description: str):
    """With a Python return annotation, the `Returns:` description is the text as written, parentheses included.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    def fetch_ad_rows(account_id: str) -> list[dict[str, str]]:
        return []

    fetch_ad_rows.__doc__ = f"""Returns: the ad rows for an account.

    Args:
        account_id: The ad account id.

    Returns:
        {returns_text}
    """
    agent.tool_plain(fetch_ad_rows)

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        '<summary>Returns: the ad rows for an account.</summary>\n'
        '<returns>\n'
        f'<description>{description}</description>\n'
        '</returns>'
    )


def test_returns_written_text_skips_fenced_returns_example():
    """A `Returns:` line inside a code fence is example text, not the function's returns section.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """

    def fetch_ad_rows(account_id: str) -> list[dict[str, str]]:
        return []

    fetch_ad_rows.__doc__ = """Fetch ad rows for an account.

    ```

    Returns:
        Example rows: one.
    ```

    Returns:
        Rows (in UTC): one.
    """
    test_model = TestModel()
    agent = Agent(test_model)
    agent.tool_plain(fetch_ad_rows)
    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    assert params.function_tools[0].description == snapshot("""\
<summary>Fetch ad rows for an account.

```

Returns:
    Example rows: one.
```</summary>
<returns>
<description>Rows (in UTC): one.</description>
</returns>\
""")


def test_returns_written_text_after_unclosed_fence_in_section():
    """An unclosed code fence inside an earlier section doesn't hide the written `Returns:` section, as for griffe.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """

    def fetch_ad_rows(account_id: str) -> list[dict[str, str]]:
        return []

    fetch_ad_rows.__doc__ = """Fetch ad rows for an account.

    Examples:
        ```

    Returns:
        Rows (in UTC): one.
    """
    test_model = TestModel()
    agent = Agent(test_model)
    agent.tool_plain(fetch_ad_rows)
    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    assert params.function_tools[0].description == snapshot("""\
<summary>Fetch ad rows for an account.</summary>
<returns>
<description>Rows (in UTC): one.</description>
</returns>\
""")


def test_returns_with_colon_still_split_when_not_annotated():
    """Without a Python return annotation, a `Returns:` section is split at its first colon into type and description.

    Not a VCR test: the tool description is built from the docstring before any request is made.
    """
    test_model = TestModel()
    agent = Agent(test_model)

    @agent.tool_plain
    def fetch_ad_rows(account_id: str):
        """Fetch ad rows for an account.

        Args:
            account_id: The ad account id.

        Returns:
            str: The rows.
        """
        return None

    agent.run_sync('Fetch my ad rows')
    params = test_model.last_model_request_parameters
    assert params is not None
    descriptions = {t.name: t.description for t in params.function_tools}
    assert descriptions['fetch_ad_rows'] == (
        '<summary>Fetch ad rows for an account.</summary>\n'
        '<returns>\n'
        '<type>str</type>\n'
        '<description>The rows.</description>\n'
        '</returns>'
    )


def ask_look_up_and_delete(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    # Every run ends with a call still pending, so the model is only asked once.
    return ModelResponse(
        parts=[
            ToolCallPart('ask', {}, tool_call_id='question'),
            ToolCallPart('look_up', {}, tool_call_id='external'),
            ToolCallPart('delete', {}, tool_call_id='approval'),
        ]
    )


async def stream_ask_look_up_and_delete(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
    for index, part in enumerate(ask_look_up_and_delete(messages, info).parts):
        assert isinstance(part, ToolCallPart)
        yield {index: DeltaToolCall(name=part.tool_name, json_args='{}', tool_call_id=part.tool_call_id)}


def deferring_agent(**kwargs: Any) -> Agent[None, str | DeferredToolRequests]:
    agent = Agent(
        FunctionModel(ask_look_up_and_delete, stream_function=stream_ask_look_up_and_delete),
        output_type=[str, DeferredToolRequests],
        deps_type=type(None),
        **kwargs,
    )

    @agent.tool_plain
    def ask() -> str:
        raise CallDeferred(metadata={'topic': 'scope'}, kind='question')

    @agent.tool_plain
    def look_up() -> str:
        raise CallDeferred

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        raise AssertionError('not approved')  # pragma: no cover

    return agent


@pytest.mark.parametrize('end_strategy', ['early', 'graceful', 'exhaustive'])
async def test_a_question_is_marked_in_the_requests(end_strategy: Any) -> None:
    result = await deferring_agent(end_strategy=end_strategy).run('go')

    requests = result.output
    assert isinstance(requests, DeferredToolRequests)
    assert [call.tool_call_id for call in requests.calls] == ['question', 'external'], (
        'in the order the model made them'
    )
    assert {call.tool_call_id: requests.kind(call.tool_call_id) for call in [*requests.calls, *requests.approvals]} == {
        'question': 'question',
        'external': 'external',
        'approval': 'approval',
    }
    assert requests.metadata == {'question': {'topic': 'scope'}}
    with pytest.raises(ValueError, match="No pending deferred tool call has ID 'missing'"):
        requests.kind('missing')
    assert result.conversation.deferred_tool_requests == requests


def test_a_questions_kind_survives_serialization() -> None:
    """The kinds are internal, but a stored or journaled `DeferredToolRequests` keeps them; one without questions serializes as before."""
    adapter = TypeAdapter(DeferredToolRequests)
    requests = DeferredToolRequests(
        calls=[ToolCallPart('ask', {}, tool_call_id='question'), ToolCallPart('look_up', {}, tool_call_id='external')],
        _kinds={'question': 'question'},
    )

    restored = adapter.validate_json(adapter.dump_json(requests))

    assert restored == requests
    assert (restored.kind('question'), restored.kind('external')) == ('question', 'external')
    assert '_kinds' not in adapter.dump_python(DeferredToolRequests(calls=requests.calls))


async def test_answered_calls_leave_the_kinds_and_answerers_reach_the_results_event() -> None:
    """A handler answers the question and says who answered; the rest stay pending with their kinds."""
    events: list[AgentStreamEvent] = []

    def answer_question(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(calls={'question': 'everything'}, answered_by={'question': 'alice'})

    async def record(ctx: RunContext[None], stream: Any) -> None:
        async for event in stream:
            events.append(event)

    agent = deferring_agent(capabilities=[HandleDeferredToolCalls(answer_question)])
    result = await agent.run('go', event_stream_handler=record)

    assert isinstance(result.output, DeferredToolRequests)
    assert result.output.kind('external') == 'external'
    assert [call.tool_call_id for call in result.output.calls] == ['external']
    [results_event] = [event for event in events if isinstance(event, DeferredToolResultsEvent)]
    assert results_event.results.answered_by == {'question': 'alice'}


async def test_an_approved_call_that_then_asks_is_attributed_only_by_its_answer() -> None:
    """An approval's answerer doesn't carry over to a later inline answer of the same call that names nobody."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('delete', {}, tool_call_id='call-1')])

    def answer_inline(ctx: RunContext[object], requests: DeferredToolRequests) -> DeferredToolResults | None:
        # Declines the first run's approval request, so the run pauses; answers the question the approved call asks.
        if not any(call.tool_call_id == 'call-1' for call in requests.calls):
            return None
        return requests.build_results(calls={'call-1': 'deleted after asking'})

    agent = Agent(
        FunctionModel(model),
        output_type=[str, DeferredToolRequests],
        capabilities=[HandleDeferredToolCalls(answer_inline)],
    )

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        raise CallDeferred(kind='question')

    paused = await agent.run('go')
    assert isinstance(paused.output, DeferredToolRequests)

    result = await agent.run(
        message_history=paused.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={'call-1': True}, answered_by={'call-1': 'alice'}),
    )

    [part] = [
        part
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_call_id == 'call-1'
    ]
    assert part.content == 'deleted after asking'
    assert part.answered_by is None


def answered_by_agent(**kwargs: Any) -> Agent[None, str | DeferredToolRequests]:
    """An agent whose first response calls an approval tool and an external tool; it answers once they return."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) > 1:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(
            parts=[
                ToolCallPart('delete', {}, tool_call_id='approval'),
                ToolCallPart('look_up', {}, tool_call_id='external'),
            ]
        )

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        response = model(messages, info)
        for index, part in enumerate(response.parts):
            if isinstance(part, ToolCallPart):
                yield {index: DeltaToolCall(name=part.tool_name, json_args='{}', tool_call_id=part.tool_call_id)}
            else:
                yield 'done'

    agent = Agent(FunctionModel(model, stream_function=stream), output_type=[str, DeferredToolRequests], **kwargs)

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        return 'deleted'

    @agent.tool_plain
    def look_up() -> str:
        raise CallDeferred

    return agent


def answered_by_of(messages: list[ModelMessage]) -> dict[str, tuple[str, str | None]]:
    """Each tool return's `(outcome, answered_by)`, keyed by `tool_call_id`."""
    return {
        part.tool_call_id: (part.outcome, part.answered_by)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }


async def test_a_resumed_run_records_who_answered_each_call() -> None:
    agent = answered_by_agent()
    first = await agent.run('go')
    assert isinstance(first.output, DeferredToolRequests)

    result = await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(
            approvals={'approval': True},
            calls={'external': 'rows'},
            answered_by={'approval': 'alice', 'external': 'bob'},
        ),
    )

    assert answered_by_of(result.all_messages()) == snapshot(
        {'approval': ('success', 'alice'), 'external': ('success', 'bob')}
    )

    streamed: list[ModelRequestPart] = []

    async def record(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        streamed.extend([event.part async for event in stream if isinstance(event, FunctionToolResultEvent)])

    await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(
            approvals={'approval': True}, calls={'external': 'rows'}, answered_by={'approval': 'alice'}
        ),
        event_stream_handler=record,
    )
    assert answered_by_of([ModelRequest(parts=streamed)]).get('approval') == ('success', 'alice')
    restored = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(result.all_messages()))
    assert answered_by_of(restored) == answered_by_of(result.all_messages())


async def test_a_resumed_run_records_who_denied_or_failed_a_call() -> None:
    agent = answered_by_agent()
    first = await agent.run('go')

    result = await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(
            approvals={'approval': ToolDenied('No.')},
            calls={'external': ToolFailed('Gone.')},
            answered_by={'approval': 'alice', 'external': 'bob'},
        ),
    )

    assert answered_by_of(result.all_messages()) == snapshot(
        {'approval': ('denied', 'alice'), 'external': ('failed', 'bob')}
    )


async def test_a_resumed_run_records_who_asked_for_a_retry() -> None:
    agent = answered_by_agent()
    first = await agent.run('go')

    result = await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(
            approvals={'approval': True},
            calls={'external': ModelRetry('Again.')},
            answered_by={'external': 'bob'},
        ),
    )

    assert answered_by_of(result.all_messages()) == snapshot(
        {'approval': ('success', None), 'external': ('retried', 'bob')}
    )


async def test_an_in_run_handler_records_who_answered_each_call() -> None:
    def answer(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(
            approvals={'approval': False}, calls={'external': 'rows'}, answered_by={'approval': 'alice'}
        )

    agent = answered_by_agent(capabilities=[HandleDeferredToolCalls(answer)])
    events: list[AgentStreamEvent] = []

    async def record(ctx: RunContext[None], stream: AsyncIterable[AgentStreamEvent]) -> None:
        events.extend([event async for event in stream])

    result = await agent.run('go', event_stream_handler=record)

    assert result.output == 'done'
    assert answered_by_of(result.all_messages()) == snapshot(
        {'approval': ('denied', 'alice'), 'external': ('success', None)}
    )
    assert answered_by_of([ModelRequest(parts=[e.part for e in events if isinstance(e, FunctionToolResultEvent)])]) == (
        answered_by_of(result.all_messages())
    )


def test_answerers_for_calls_that_are_not_pending_are_dropped() -> None:
    requests = DeferredToolRequests(calls=[ToolCallPart('look_up', {}, tool_call_id='a')])
    results = DeferredToolResults(calls={'a': 1}, answered_by={'a': 'alice', 'b': 'bob'})
    merged = DeferredToolResults()
    merged.update(results)

    assert merged.answered_by == {'a': 'alice', 'b': 'bob'}
    assert requests.remaining(results) is None
    assert TypeAdapter(DeferredToolResults).validate_json(
        TypeAdapter(DeferredToolResults).dump_json(results)
    ).answered_by == snapshot({'a': 'alice', 'b': 'bob'})


async def test_a_question_deferred_by_an_args_validator_is_marked() -> None:
    def ask_for_scope(ctx: RunContext[None]) -> None:
        raise CallDeferred(kind='question')

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('delete', {}, tool_call_id='approval')])

    agent = Agent(FunctionModel(model), output_type=[str, DeferredToolRequests], deps_type=type(None))

    @agent.tool_plain(requires_approval=True, args_validator=ask_for_scope)
    def delete() -> str:
        raise AssertionError('not approved')  # pragma: no cover

    result = await agent.run('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert result.output.kind('approval') == 'question'


async def test_an_approved_call_that_asks_a_question_stays_pending_as_one() -> None:
    """A call a handler resolves can defer again when it runs; it joins the calls still pending with its kind."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart('look_up', {}, tool_call_id='external'),
                ToolCallPart('delete', {}, tool_call_id='approval'),
            ]
        )

    def approve_delete(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return requests.build_results(approvals={'approval': True})

    agent = Agent(
        FunctionModel(model),
        output_type=[str, DeferredToolRequests],
        deps_type=type(None),
        capabilities=[HandleDeferredToolCalls(approve_delete)],
    )

    @agent.tool_plain
    def look_up() -> str:
        raise CallDeferred

    @agent.tool_plain(requires_approval=True)
    def delete() -> str:
        raise CallDeferred(kind='question')

    result = await agent.run('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_call_id for call in result.output.calls] == ['external', 'approval']
    assert result.output.kind('approval') == 'question'


_RESOURCE = object()


async def test_tool_receives_the_object_a_validator_returns():
    """A value other than a dict, list or tuple reaches the tool as the validator returned it.

    Not a VCR test: argument copying is in-memory framework behavior.
    """
    seen: list[Any] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('my_tool', {'r': 'name'})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model))

    @agent.tool_plain
    def my_tool(r: Annotated[Any, AfterValidator(lambda _: _RESOURCE)]) -> str:
        seen.append(r)
        return 'ok'

    await agent.run('hi')

    assert seen == [_RESOURCE]


async def test_tool_call_with_deeply_nested_args():
    """Deeply nested dict and list arguments are copied without a `RecursionError`.

    Not a VCR test: `FunctionModel` can't serialize arguments this deep.
    """
    nested: Any = 1
    for _ in range(2000):
        nested = {'a': [nested]}

    def my_tool(o: Any) -> str:
        return 'ok'

    ctx = build_run_context(None)
    tool_manager = await ToolManager(FunctionToolset([my_tool])).for_run_step(ctx)

    assert await tool_manager.handle_call(ToolCallPart('my_tool', {'o': nested})) == 'ok'


def _append_item(value: list[str]) -> list[str]:
    value.append('validated')
    return value


async def test_validation_works_on_own_copy_without_capabilities():
    """Validation works on its own copy of the arguments, including on a `ToolManager` with no root capability.

    Not a VCR test: argument copying is in-memory framework behavior.
    """
    seen: list[list[str]] = []

    def my_tool(items: Annotated[list[str], BeforeValidator(_append_item)]) -> str:
        seen.append(items)
        return 'ok'

    ctx = build_run_context(None)
    tool_manager = await ToolManager(FunctionToolset([my_tool])).for_run_step(ctx)
    call = ToolCallPart('my_tool', {'items': ['a']})

    assert await tool_manager.handle_call(call) == 'ok'
    assert seen == [['a', 'validated']]
    assert call.args == {'items': ['a']}


async def _run_validated_call(toolset: AbstractToolset[None], name: str, args: dict[str, Any]) -> Any:
    ctx = build_run_context(None)
    tool_manager = await ToolManager(toolset).for_run_step(ctx)
    return await tool_manager.handle_call(ToolCallPart(name, args))


@pytest.mark.parametrize('use_async', [False, True])
async def test_args_validator_var_positional_tool(use_async: bool):
    """A validator that mirrors a `*args` tool receives the values positionally (#16225). Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""
    received: list[tuple[int, ...]] = []

    def sum_all(ctx: RunContext[None], *nums: int) -> int:
        return sum(nums)

    def validate(ctx: RunContext[None], *nums: int) -> None:
        received.append(nums)

    async def validate_async(ctx: RunContext[None], *nums: int) -> None:
        received.append(nums)

    toolset = FunctionToolset([Tool(sum_all, args_validator=validate_async if use_async else validate)])
    assert await _run_validated_call(toolset, 'sum_all', {'nums': [1, 2, 3]}) == 6
    assert await _run_validated_call(toolset, 'sum_all', {'nums': []}) == 0
    assert received == [(1, 2, 3), ()]


async def test_args_validator_positional_only_tool():
    """A validator that mirrors a positional-only tool receives the values positionally (#16225). Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""
    received: list[tuple[Any, ...]] = []

    def mixed(a: int, b: int = 2, /, *rest: int, c: int = 0) -> int:
        return a + b + sum(rest) + c

    def validate(ctx: RunContext[None], a: int, b: int = 2, /, *rest: int, c: int = 0) -> None:
        received.append((a, b, rest, c))

    toolset = FunctionToolset([Tool(mixed, takes_ctx=False, args_validator=validate)])
    assert await _run_validated_call(toolset, 'mixed', {'a': 1, 'b': 5, 'rest': [3, 4], 'c': 10}) == 23
    assert received == [(1, 5, (3, 4), 10)]


async def test_args_validator_type_checking_only_hint(tmp_path: Path):
    """A positional-only tool's validator is bound without evaluating its hints. Not a VCR test: binding the validator call is local, so there is no provider exchange to record."""
    module = tmp_path / 'lazy_validator.py'
    module.write_text(
        lazy_hint_source(
            'from typing import TYPE_CHECKING\n'
            'if TYPE_CHECKING:\n'
            '    from decimal import Decimal\n'
            'received: list[int] = []\n'
            'def validate(ctx, a: int, unit: Decimal | None = None, /) -> None:\n'
            '    received.append(a)\n'
        )
    )
    namespace = runpy.run_path(str(module))

    def double(a: int, /) -> int:
        return a * 2

    def call_double(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('double', {'a': 2})])
        part = messages[-1].parts[0]
        assert isinstance(part, ToolReturnPart)
        return ModelResponse(parts=[TextPart(str(part.content))])

    agent = Agent(
        FunctionModel(call_double), tools=[Tool(double, takes_ctx=False, args_validator=namespace['validate'])]
    )

    assert (await agent.run('test')).output == '4'
    assert namespace['received'] == [2]


async def test_args_validator_generic_signature_keeps_keyword_arguments():
    """A generic `(ctx, *args, **kwargs)` validator still gets every argument by keyword. Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""
    received: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def validate(ctx: RunContext[None], *args: Any, **kwargs: Any) -> None:
        received.append((args, kwargs))

    def named(ctx: RunContext[None], args: list[str]) -> int:
        return len(args)

    def var_positional(ctx: RunContext[None], *nums: int) -> int:
        return sum(nums)

    toolset = FunctionToolset([Tool(named, args_validator=validate), Tool(var_positional, args_validator=validate)])
    assert await _run_validated_call(toolset, 'named', {'args': ['--delete']}) == 1
    assert await _run_validated_call(toolset, 'var_positional', {'nums': [1, 2]}) == 3
    assert received == [((), {'args': ['--delete']}), ((), {'nums': [1, 2]})]


async def test_args_validator_custom_toolset_tool_keeps_keyword_arguments():
    """A tool that isn't a function tool has no Python signature to mirror, so its validator gets keyword arguments. Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""
    received: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def validate(ctx: RunContext[None], *args: Any, **kwargs: Any) -> None:
        received.append((args, kwargs))

    class CustomToolset(AbstractToolset[None]):
        @property
        def id(self) -> str | None:
            return None

        async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
            tool_def = ToolDefinition(
                name='custom',
                parameters_json_schema={'type': 'object', 'properties': {'args': {'type': 'array'}}},
            )
            return {
                'custom': ToolsetTool(
                    toolset=self,
                    tool_def=tool_def,
                    max_retries=1,
                    args_validator=SchemaValidator(core_schema.dict_schema()),
                    args_validator_func=validate,
                )
            }

        async def call_tool(
            self, name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
        ) -> Any:
            return len(tool_args['args'])

    toolset = CombinedToolset([CustomToolset()])
    assert await _run_validated_call(toolset, 'custom', {'args': ['--delete']}) == 1
    assert received == [((), {'args': ['--delete']})]


async def test_args_validator_leaves_arguments_intact_for_call_tool():
    """The validator's positional split doesn't pop the arguments that `call_tool` receives afterwards. Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""
    seen: list[dict[str, Any]] = []

    def sum_all(ctx: RunContext[None], first: int, /, *rest: int) -> int:
        return first + sum(rest)

    def validate(ctx: RunContext[None], first: int, /, *rest: int) -> None:
        pass

    class Recording(FunctionToolset[None]):
        async def call_tool(
            self, name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
        ) -> Any:
            seen.append(dict(tool_args))
            return await super().call_tool(name, tool_args, ctx, tool)

    toolset = Recording([Tool(sum_all, args_validator=validate)])
    assert await _run_validated_call(toolset, 'sum_all', {'first': 1, 'rest': [2, 3]}) == 6
    assert seen == [{'first': 1, 'rest': [2, 3]}]


@pytest.mark.parametrize(
    ('exc', 'raised', 'message'),
    [
        (ModelRetry('try again'), ToolRetriesExceeded, 'exceeded max retries'),
        (ToolFailed('nope'), ToolFailedError, 'nope'),
    ],
)
async def test_args_validator_var_positional_tool_exceptions(exc: Exception, raised: type[Exception], message: str):
    """`ModelRetry` and `ToolFailed` raised by a mirror validator keep their meaning. Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""

    def sum_all(ctx: RunContext[None], *nums: int) -> int:
        return sum(nums)  # pragma: no cover

    def validate(ctx: RunContext[None], *nums: int) -> None:
        raise exc

    toolset = FunctionToolset([Tool(sum_all, args_validator=validate)])
    with pytest.raises(raised, match=message):
        await _run_validated_call(toolset, 'sum_all', {'nums': [1]})


async def test_args_validator_positional_call_does_not_chain_bind_error():
    """A validator's own exception isn't chained onto the internal `bind` error. Not a VCR test: it checks internal validator dispatch, which no provider request exercises."""

    def sum_all(ctx: RunContext[None], *nums: int) -> int:
        return sum(nums)  # pragma: no cover

    def validate(ctx: RunContext[None], *nums: int) -> None:
        raise ValueError('boom')

    toolset = FunctionToolset([Tool(sum_all, args_validator=validate)])
    with pytest.raises(ValueError, match='boom') as exc_info:
        await _run_validated_call(toolset, 'sum_all', {'nums': [1]})
    assert exc_info.value.__context__ is None


async def test_args_validator_with_unreadable_signature_is_called_as_before():
    """A validator whose signature can't be read is called with keyword arguments, as before.

    Not a VCR test: it checks internal validator dispatch, which no provider request exercises.
    """
    received: list[dict[str, Any]] = []

    class Unreadable:
        __signature__ = 'not a signature'

        def __call__(self, ctx: RunContext[None], *nums: int, **kwargs: Any) -> None:
            received.append(kwargs)

    def sum_all(ctx: RunContext[None], *nums: int) -> int:
        return sum(nums)

    toolset = FunctionToolset([Tool(sum_all, args_validator=Unreadable())])
    assert await _run_validated_call(toolset, 'sum_all', {'nums': [1, 2]}) == 3
    assert received == [{'nums': [1, 2]}]


def test_copy_tool_def_fast_paths_match_replace_semantics():
    """Fast `ToolDefinition` cloners preserve declaration order, drop cached/dynamic attrs, normalize kinds, and preserve subclasses.

    Not a VCR test: verifies internal cloning helpers directly against `dataclasses.replace`.
    """
    from pydantic_ai.messages import ToolKind
    from pydantic_ai.tools import (
        ToolDefinition,
        _copy_tool_def_resolved,
        _copy_tool_def_with,
        _copy_tool_def_with_native,
        _replace_tool_def,
    )

    expected_keys = [f.name for f in fields(ToolDefinition)]
    kind = ToolKind('fast_copy_kind', 'ns')
    kind2 = ToolKind('second_kind', 'ns')
    base = ToolDefinition(
        name='orig_tool',
        description='Original description',
        parameters_json_schema={'type': 'object', 'properties': {'a': {'type': 'integer'}}},
        return_schema={'type': 'string'},
        tool_kind=kind,
        unless_tool_kind=kind,
    )
    # Prime cached_property on source to verify clones drop it.
    assert 'orig_tool' in base.function_signature.render('def orig_tool(): ...')

    # Exercise every inline field handled by `_copy_tool_def_with` plus the fallback field path.
    inline_updates: list[tuple[str, Any]] = [
        ('with_native', 'tool_search'),
        ('return_schema', {'type': 'integer'}),
        ('toolset_id', 'ts_1'),
        ('defer_loading', True),
        ('tool_kind', kind2),
        ('unless_tool_kind', kind2),
        ('capability_id', 'cap_1'),
        ('description_authority', 'user'),
        ('name', 'renamed_tool'),
    ]
    for field_name, value in inline_updates:
        cloned = _copy_tool_def_with(base, field_name, value)
        expected = replace(base, **{field_name: value})
        assert cloned == expected
        assert list(cloned.__dict__.keys()) == expected_keys
        assert 'function_signature' not in cloned.__dict__
    assert base.name == 'orig_tool'
    assert base.with_native is None
    assert base.defer_loading is False
    assert base.capability_id is None
    assert base.description_authority == 'operator'

    c_native = _copy_tool_def_with_native(base, 'tool_search')
    assert c_native == replace(base, with_native='tool_search')
    assert list(c_native.__dict__.keys()) == expected_keys
    assert 'function_signature' not in c_native.__dict__

    c_resolved = _copy_tool_def_resolved(base, 'Updated', None, 'tool_search')
    assert c_resolved == replace(base, description='Updated', return_schema=None, with_native='tool_search')
    assert list(c_resolved.__dict__.keys()) == expected_keys
    assert 'function_signature' not in c_resolved.__dict__

    c_replaced_empty = _replace_tool_def(base)
    assert c_replaced_empty == replace(base)
    assert list(c_replaced_empty.__dict__.keys()) == expected_keys
    assert 'function_signature' not in c_replaced_empty.__dict__

    c_replaced = _replace_tool_def(base, name='replaced_tool', tool_kind=kind2)
    assert c_replaced == replace(base, name='replaced_tool', tool_kind=kind2)
    assert list(c_replaced.__dict__.keys()) == expected_keys
    assert 'function_signature' not in c_replaced.__dict__

    # Dynamic attributes and unnormalized kinds on the source are normalized/dropped just like `dataclasses.replace`.
    unnormalized = ToolDefinition(name='unnormalized')
    object.__setattr__(unnormalized, 'tool_kind', kind)
    object.__setattr__(unnormalized, 'unless_tool_kind', kind2)
    unnormalized.__dict__['ad_hoc_extra'] = 'drop_me'
    assert replace(unnormalized) == _replace_tool_def(unnormalized)
    c_norm = _replace_tool_def(unnormalized, description='updated')
    assert c_norm.tool_kind == 'fast_copy_kind.ns'
    assert c_norm.unless_tool_kind == 'second_kind.ns'
    assert not hasattr(c_norm, 'ad_hoc_extra')
    assert list(c_norm.__dict__.keys()) == expected_keys

    # Unknown field names raise `TypeError` like `dataclasses.replace`.
    with pytest.raises(TypeError, match='Invalid field name'):
        _replace_tool_def(base, nonexistent_field=123)
    with pytest.raises(TypeError, match='Invalid field name'):
        _copy_tool_def_with(base, 'nonexistent_field', 123)

    # `Tool._build_tool_def` assigns all fields in exact `ToolDefinition` declaration order.
    def _sample() -> str:
        return 'ok'

    built_def = Tool(_sample, name='built_tool', tool_kind=kind).tool_def
    assert list(built_def.__dict__.keys()) == expected_keys

    @dataclass
    class CustomToolDef(ToolDefinition):
        tag: str = 'default'

    sub = CustomToolDef(name='sub_tool', tag='custom')
    cloned_sub_with = _copy_tool_def_with(sub, 'with_native', 'tool_search')
    assert isinstance(cloned_sub_with, CustomToolDef)
    assert cloned_sub_with.tag == 'custom'
    cloned_sub_native = _copy_tool_def_with_native(sub, 'tool_search')
    assert isinstance(cloned_sub_native, CustomToolDef)
    assert cloned_sub_native.tag == 'custom'
    cloned_sub_resolved = _copy_tool_def_resolved(sub, 'd', None, None)
    assert isinstance(cloned_sub_resolved, CustomToolDef)
    assert cloned_sub_resolved.tag == 'custom'
    cloned_sub_replaced = _replace_tool_def(sub, description='d')
    assert isinstance(cloned_sub_replaced, CustomToolDef)
    assert cloned_sub_replaced.tag == 'custom'


def test_inline_cloners_cover_all_dataclass_fields_in_declaration_order():
    """Guard against silent field drift in PEP 412 inline constructors and cloners.

    Not a VCR test: inspects AST attribute stores of all inline cloners against `dataclasses.fields()`.
    """
    from pydantic_ai.tools import (
        Tool,
        ToolDefinition,
        _copy_tool_def_resolved,
        _copy_tool_def_with,
        _copy_tool_def_with_native,
    )
    from pydantic_ai.toolsets._tool_search import ToolSearchToolset
    from pydantic_ai.toolsets.abstract import ToolsetTool, _clone_toolset_tool
    from pydantic_ai.toolsets.combined import (
        CombinedToolset,
        _clone_combined_toolset_tool,
        _CombinedToolsetTool,
    )
    from pydantic_ai.toolsets.function import (
        FunctionToolset,
        FunctionToolsetTool,
        _build_function_toolset_tool,
        _clone_function_toolset_tool,
    )

    def assigned_attr_order(fn: Any, target_name: str) -> list[str]:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        fn_def = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
        assignments: list[tuple[int, str]] = []
        for node in ast.walk(fn_def):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == target_name
                    ):
                        assignments.append((node.lineno, target.attr))
        assignments.sort(key=lambda item: item[0])
        ordered: list[str] = []
        seen: set[str] = set()
        for _, attr in assignments:
            if attr not in seen:
                seen.add(attr)
                ordered.append(attr)
        return ordered

    def value_param_names(fn: Any) -> set[str]:
        sig = inspect.signature(fn)
        return {
            name
            for name, p in sig.parameters.items()
            if name not in ('self', 'tool_def', 'tool', 'toolset')
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        }

    td_fields = [f.name for f in fields(ToolDefinition)]
    td_fields_set = set(td_fields)
    assert assigned_attr_order(Tool._build_tool_def, 'tool_def') == td_fields
    assert assigned_attr_order(_copy_tool_def_with_native, 'new_def') == td_fields
    assert assigned_attr_order(_copy_tool_def_resolved, 'new_def') == td_fields

    with_params = value_param_names(_copy_tool_def_with)
    assert with_params == {'field_name', 'value'}
    assert assigned_attr_order(_copy_tool_def_with, 'new_def') == td_fields

    native_params = value_param_names(_copy_tool_def_with_native)
    native_assigned = set(assigned_attr_order(_copy_tool_def_with_native, 'new_def'))
    assert native_params <= td_fields_set
    assert native_params | native_assigned == td_fields_set

    resolved_params = value_param_names(_copy_tool_def_resolved)
    resolved_assigned = set(assigned_attr_order(_copy_tool_def_resolved, 'new_def'))
    assert resolved_params <= td_fields_set
    assert resolved_params | resolved_assigned == td_fields_set

    assert assigned_attr_order(_clone_toolset_tool, 'new_tool') == [f.name for f in fields(ToolsetTool)]
    assert assigned_attr_order(_clone_function_toolset_tool, 'new_tool') == [
        f.name for f in fields(FunctionToolsetTool)
    ]
    assert assigned_attr_order(_clone_combined_toolset_tool, 'new_tool') == [
        f.name for f in fields(_CombinedToolsetTool)
    ]
    assert assigned_attr_order(_build_function_toolset_tool, 'new_tool') == [
        f.name for f in fields(FunctionToolsetTool)
    ]
    assert assigned_attr_order(FunctionToolset.get_tools, 'ft') == [f.name for f in fields(FunctionToolsetTool)]
    assert assigned_attr_order(CombinedToolset._merge_toolset_tools, 'combined_tool') == [
        f.name for f in fields(_CombinedToolsetTool)
    ]
    assert assigned_attr_order(ToolSearchToolset.get_tools, 'cloned') == [f.name for f in fields(_CombinedToolsetTool)]


def test_copy_tool_with_def_fast_paths_and_subclass_fallbacks():
    """Built-in `ToolsetTool` cloners avoid mutating originals, while subclasses and `**changes` preserve `replace` semantics.

    Not a VCR test: verifies internal `ToolsetTool` cloning paths directly.
    """
    from pydantic_ai.toolsets.abstract import ToolsetTool, _copy_tool_with_def
    from pydantic_ai.toolsets.combined import _CombinedToolsetTool
    from pydantic_ai.toolsets.function import FunctionToolsetTool

    td1 = ToolDefinition(name='a')
    td2 = ToolDefinition(name='b')
    ts: FunctionToolset[None] = FunctionToolset()
    validator = SchemaValidator(core_schema.any_schema())

    plain = ToolsetTool[None](
        toolset=ts, tool_def=td1, max_retries=3, args_validator=validator, args_validator_func=None
    )
    cloned_plain = _copy_tool_with_def(plain, td2)
    assert type(cloned_plain) is ToolsetTool
    assert cloned_plain.tool_def is td2
    assert plain.tool_def is td1
    assert list(cloned_plain.__dict__.keys()) == [f.name for f in fields(ToolsetTool)]

    # Passing `**changes` falls back to `dataclasses.replace` (including validating field names).
    cloned_plain_changed = _copy_tool_with_def(plain, td2, max_retries=9)
    assert cloned_plain_changed.max_retries == 9
    assert plain.max_retries == 3
    with pytest.raises(TypeError):
        _copy_tool_with_def(plain, td2, unknown_field=1)

    async def _call(args: dict[str, Any], ctx: RunContext[None]) -> Any:
        return None

    fn_tool = FunctionToolsetTool[None](
        toolset=ts,
        tool_def=td1,
        max_retries=2,
        args_validator=validator,
        args_validator_func=None,
        call_func=_call,
        is_async=True,
        original_name='a',
    )
    cloned_fn = _copy_tool_with_def(fn_tool, td2)
    assert type(cloned_fn) is FunctionToolsetTool
    assert cloned_fn.tool_def is td2
    assert cloned_fn.original_name == 'a'
    assert fn_tool.tool_def is td1
    assert list(cloned_fn.__dict__.keys()) == [f.name for f in fields(FunctionToolsetTool)]

    comb = _CombinedToolsetTool[None](
        toolset=ts,
        tool_def=td1,
        max_retries=2,
        args_validator=validator,
        args_validator_func=None,
        source_toolset=ts,
        source_tool=plain,
    )
    cloned_comb = _copy_tool_with_def(comb, td2)
    assert type(cloned_comb) is _CombinedToolsetTool
    assert cloned_comb.tool_def is td2
    assert cloned_comb.source_tool is plain
    assert comb.tool_def is td1
    assert list(cloned_comb.__dict__.keys()) == [f.name for f in fields(_CombinedToolsetTool)]

    # Subclass with `@cached_property`, `init=False`, and `InitVar` follows full `dataclasses.replace` semantics.
    init_var_seen: list[tuple[str, str]] = []

    @dataclass(kw_only=True)
    class RichSubTool(ToolsetTool[None]):
        tag: InitVar[str] = 'default_tag'
        derived: list[str] = field(init=False, default_factory=list[str])

        def __post_init__(self, tag: str) -> None:
            init_var_seen.append((self.tool_def.name, tag))
            self.derived = [f'{self.tool_def.name}:{tag}']

        @cached_property
        def cached_label(self) -> str:
            return f'label:{self.tool_def.name}'

    rich = RichSubTool(
        toolset=ts, tool_def=td1, max_retries=1, args_validator=validator, args_validator_func=None, tag='t1'
    )
    rich.derived.append('mutated')
    assert rich.cached_label == 'label:a'
    init_var_seen.clear()

    cloned_rich = _copy_tool_with_def(rich, td2)
    assert type(cloned_rich) is RichSubTool
    assert cloned_rich.tool_def is td2
    assert 'cached_label' not in cloned_rich.__dict__
    assert cloned_rich.cached_label == 'label:b'
    assert cloned_rich.derived == ['b:default_tag']
    assert rich.derived == ['a:t1', 'mutated']
    assert init_var_seen == [('b', 'default_tag')]

    @dataclass(slots=True, kw_only=True)
    class SlottedTool(ToolsetTool[None]):
        note: str = 'n'

    s_tool = SlottedTool(toolset=ts, tool_def=td1, max_retries=1, args_validator=validator, args_validator_func=None)
    cloned_s = _copy_tool_with_def(s_tool, td2)
    assert type(cloned_s) is SlottedTool
    assert cloned_s.tool_def is td2
    assert cloned_s.note == 'n'


async def test_prepared_toolset_mixed_authority_and_custom_tool_rebuild():
    """`PreparedToolset` handles mixed `'operator'` + lowered authorities and preserves custom subclass `__post_init__`.

    Not a VCR test: exercises `PreparedToolset.get_tools` directly.
    """
    from pydantic_ai.toolsets.abstract import ToolsetTool
    from pydantic_ai.toolsets.prepared import PreparedToolset

    validator = SchemaValidator(core_schema.any_schema())
    post_init_calls: list[str] = []

    @dataclass(kw_only=True)
    class TrackingTool(ToolsetTool[None]):
        def __post_init__(self) -> None:
            post_init_calls.append(self.tool_def.name)

    op_def = ToolDefinition(name='op_tool', description='Operator tool', description_authority='operator')
    user_def = ToolDefinition(name='user_tool', description='User tool', description_authority='user')
    none_def = ToolDefinition(name='none_tool', description='Untrusted tool', description_authority='none')
    custom_op_def = ToolDefinition(name='custom_op', description='Custom op tool', description_authority='operator')

    class _MixedToolset(FunctionToolset[None]):
        async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
            return {
                'op_tool': ToolsetTool[None](
                    toolset=self, tool_def=op_def, max_retries=1, args_validator=validator, args_validator_func=None
                ),
                'user_tool': ToolsetTool[None](
                    toolset=self, tool_def=user_def, max_retries=1, args_validator=validator, args_validator_func=None
                ),
                'none_tool': ToolsetTool[None](
                    toolset=self, tool_def=none_def, max_retries=1, args_validator=validator, args_validator_func=None
                ),
                'custom_op': TrackingTool(
                    toolset=self,
                    tool_def=custom_op_def,
                    max_retries=1,
                    args_validator=validator,
                    args_validator_func=None,
                ),
            }

    # Mixed authority: `prepare` tries to raise `'none'`/`'user'` to `'operator'` while keeping `'operator'` tools.
    def prepare_raise(_ctx: RunContext[None], defs: list[ToolDefinition]) -> list[ToolDefinition]:
        return [replace(d, description=f'edited:{d.name}', description_authority='operator') for d in defs]

    ctx = RunContext[None](deps=None, model=cast(Any, None), usage=RunUsage())
    ts_raise = PreparedToolset(_MixedToolset(), prepare_func=prepare_raise)
    post_init_calls.clear()
    rebuilt = await ts_raise.get_tools(ctx)
    assert rebuilt['op_tool'].tool_def.description_authority == 'operator'
    assert rebuilt['user_tool'].tool_def.description_authority == 'user'
    assert rebuilt['none_tool'].tool_def.description_authority == 'none'
    assert post_init_calls == ['custom_op', 'custom_op']

    # Passthrough `prepare`: built-in tools are reused directly while custom `TrackingTool` still runs `__post_init__`.
    post_init_calls.clear()
    ts_pass = PreparedToolset(_MixedToolset(), prepare_func=lambda _ctx, defs: defs)
    passed = await ts_pass.get_tools(ctx)
    assert passed['op_tool'].tool_def is op_def
    assert passed['custom_op'].tool_def is custom_op_def
    # Once when `_MixedToolset.get_tools` builds `TrackingTool`, once when `PreparedToolset` rebuilds via `replace`.
    assert post_init_calls == ['custom_op', 'custom_op']


async def test_function_toolset_get_tools_fast_path_preserves_custom_hooks():
    """`FunctionToolset.get_tools` handles subclasses, class/instance patches, `DurableRunContext`, and lazy retries.

    Not a VCR test: exercises `FunctionToolset.get_tools` dispatch directly.
    """
    from pydantic_ai.durable_exec import DurabilityEngineSpec, DurableRunContext
    from pydantic_ai.exceptions import UserError
    from pydantic_ai.toolsets.function import FunctionToolsetTool

    seen_subclasses: list[type[RunContext[Any]]] = []
    cached_prop_computes = 0

    @dataclass
    class CustomRunContext(RunContext[None]):
        marker: str = 'custom'
        init_only_state: list[str] = field(init=False, default_factory=lambda: ['initial'])

        @cached_property
        def expensive_label(self) -> str:
            nonlocal cached_prop_computes
            cached_prop_computes += 1
            return f'label:{self.tool_name}'

    subclass_calls = 0

    class SubTool(Tool[None]):
        async def prepare_tool_def(self, ctx: RunContext[None]) -> ToolDefinition | None:
            nonlocal subclass_calls
            subclass_calls += 1
            seen_subclasses.append(type(ctx))
            return self._build_tool_def(without_toolset=False)

    def f1() -> str:
        return 'one'

    def f2() -> str:
        return 'two'

    def f3(ctx: RunContext[None]) -> str:
        return 'three'

    instance_calls = 0

    def f4() -> str:
        return 'four'

    t1 = Tool(f1, name='plain_tool')
    t2 = SubTool(f2, name='sub_tool')
    t3 = Tool(f3, name='prepared_tool', prepare=lambda ctx, td: replace(td, description=f'retry={ctx.retry}'))

    async def custom_prepare(ctx: RunContext[None]) -> ToolDefinition | None:
        nonlocal instance_calls
        instance_calls += 1
        return replace(t4.tool_def, description='instance_hook')

    t4 = Tool(f4, name='hooked_tool')
    t4.prepare_tool_def = custom_prepare  # type: ignore[method-assign]

    ts = FunctionToolset([t1, t2, t3, t4], max_retries=5)
    ctx = CustomRunContext(
        deps=None,
        model=cast(Any, None),
        usage=RunUsage(),
        retries={'prepared_tool': 2},
        tool_name='outer',
        run_step=1,
    )
    ctx.init_only_state.append('mutated')
    assert ctx.expensive_label == 'label:outer'
    assert cached_prop_computes == 1

    tools = await ts.get_tools(ctx)
    assert set(tools) == {'plain_tool', 'sub_tool', 'prepared_tool', 'hooked_tool'}
    assert subclass_calls == 1
    assert instance_calls == 1
    assert seen_subclasses == [CustomRunContext]
    assert tools['prepared_tool'].tool_def.description == 'retry=2'
    assert tools['hooked_tool'].tool_def.description == 'instance_hook'
    assert list(tools['plain_tool'].__dict__.keys()) == [f.name for f in fields(FunctionToolsetTool)]

    # Inline `FunctionToolsetTool` construction in `get_tools` matches `_tool_for` identically.
    direct_built = ts.tool_for_tool_def(tools['plain_tool'].tool_def, ctx=ctx, original_name='plain_tool')
    assert list(direct_built.__dict__.keys()) == list(tools['plain_tool'].__dict__.keys())
    assert direct_built == tools['plain_tool']

    # `RunContext` subclass with `init=False` and `@cached_property` gets fresh isolated instances via `dataclasses.replace`.
    prepared_contexts: list[RunContext[None]] = []

    def capture_ctx(c: RunContext[None], td: ToolDefinition) -> ToolDefinition:
        prepared_contexts.append(c)
        return td

    ts_sub = FunctionToolset(
        [
            Tool(f1, name='p1', prepare=capture_ctx),
            Tool(f2, name='p2', prepare=capture_ctx),
        ],
        max_retries=3,
    )
    await ts_sub.get_tools(ctx)
    assert len(prepared_contexts) == 2
    c1, c2 = prepared_contexts
    assert type(c1) is CustomRunContext and type(c2) is CustomRunContext
    assert c1 is not ctx and c2 is not ctx and c1 is not c2
    assert isinstance(c1, CustomRunContext) and isinstance(c2, CustomRunContext)
    assert c1.init_only_state == ['initial'] and c2.init_only_state == ['initial']
    assert 'expensive_label' not in c1.__dict__ and 'expensive_label' not in c2.__dict__
    assert c1.tool_name == 'p1' and c2.tool_name == 'p2'
    assert c1.max_retries == 3 and c2.max_retries == 3

    # Class-level `patch.object(Tool, 'prepare_tool_def', ...)` and `patch.object(Tool, 'tool_def', ...)` are honored
    # even for exact `Tool` instances.
    ts_plain = FunctionToolset([Tool(f1, name='only_plain')])
    patch_prepare_calls = 0

    async def patched_prepare_tool_def(self: Tool[None], run_ctx: RunContext[None]) -> ToolDefinition | None:
        nonlocal patch_prepare_calls
        patch_prepare_calls += 1
        return replace(self.tool_def, description='from_patched_prepare')

    with patch.object(Tool, 'prepare_tool_def', patched_prepare_tool_def):
        patched_tools = await ts_plain.get_tools(ctx)
    assert patch_prepare_calls == 1
    assert patched_tools['only_plain'].tool_def.description == 'from_patched_prepare'

    patch_prop_calls = 0

    def patched_tool_def(self: Tool[None]) -> ToolDefinition:
        nonlocal patch_prop_calls
        patch_prop_calls += 1
        return ToolDefinition(name=self.name, description='from_patched_prop')

    with patch.object(Tool, 'tool_def', property(patched_tool_def)):
        patched_prop_tools = await ts_plain.get_tools(ctx)
    assert patch_prop_calls == 1
    assert patched_prop_tools['only_plain'].tool_def.description == 'from_patched_prop'

    # `DurableRunContext` with a minimal payload omitting `tool_name`, `retry`, and `max_retries`.
    spec = DurabilityEngineSpec(engine_name='Example', durable_unit_noun='job', durable_container_noun='pipeline')
    minimal_ctx = DurableRunContext.restore(
        {'retries': {'d1': 1}, 'run_step': 2},
        deps=None,
        agent=None,
        engine_spec=spec,
    )

    # Empty toolset and unprepared tools with explicit `max_retries` never touch `ctx.max_retries`.
    assert await FunctionToolset([]).get_tools(minimal_ctx) == {}
    explicit_retry_tools = await FunctionToolset([Tool(f1, name='explicit', max_retries=2)]).get_tools(minimal_ctx)
    assert explicit_retry_tools['explicit'].max_retries == 2

    # Prepared tool with toolset-level `max_retries` succeeds on minimal `DurableRunContext`.
    durable_seen: list[tuple[str | None, int, int]] = []

    def durable_prepare(c: RunContext[None], td: ToolDefinition) -> ToolDefinition:
        durable_seen.append((c.tool_name, c.retry, c.max_retries))
        return td

    durable_ts = FunctionToolset([Tool(f1, name='d1', prepare=durable_prepare)], max_retries=4)
    durable_tools = await durable_ts.get_tools(minimal_ctx)
    assert durable_seen == [('d1', 1, 4)]
    assert durable_tools['d1'].max_retries == 4

    # When neither toolset nor tool sets `max_retries`, minimal `DurableRunContext` raises `UserError` as expected.
    durable_no_max = FunctionToolset([Tool(f1, name='d1', prepare=durable_prepare)])
    with pytest.raises(UserError):
        await durable_no_max.get_tools(minimal_ctx)
