"""This module contains tests for the testing module."""

from __future__ import annotations as _annotations

import asyncio
import dataclasses
import json
import re
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from ipaddress import IPv4Address, IPv6Address
from typing import Annotated, Any, Literal
from uuid import UUID

import pytest
from annotated_types import Ge, Gt, Le, Lt, MaxLen, MinLen
from anyio import Event
from jsonschema import FormatChecker
from jsonschema.validators import validator_for
from pydantic import (
    AnyUrl,
    BaseModel,
    Discriminator,
    EmailStr,
    Field,
    SecretStr,
    StringConstraints,
    Tag,
    TypeAdapter,
    ValidationError,
    create_model,
)
from pydantic.fields import FieldInfo
from typing_extensions import TypeForm

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    AudioUrl,
    BinaryContent,
    ImageUrl,
    ModelRequest,
    ModelResponse,
    ModelRetry,
    RetryInfo,
    RunContext,
    StructuredDict,
    TextPart,
    Tool,
    ToolCallPart,
    ToolOutput,
    ToolReturn,
    ToolReturnPart,
    UserPromptPart,
    VideoUrl,
)
from pydantic_ai._json_schema import JsonSchema
from pydantic_ai._json_schema_keywords import Subschema, iter_subschemas
from pydantic_ai.capabilities import NativeTool, WebSearch
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ToolAvailabilityDeltaPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.test import TestModel, _chars, _JsonSchemaTestData  # pyright: ignore[reportPrivateUsage]
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.output import OutputSpec
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage, RunUsage

from .._inline_snapshot import snapshot
from ..conftest import IsDatetime, IsNow, IsStr


def test_response_metadata_consistent_between_run_and_run_stream():
    """Regression test for #6062: TestModel response metadata should not depend on run mode."""
    agent = Agent(model=TestModel())

    run_result = agent.run_sync('hello')

    stream_result = agent.run_stream_sync('hello')
    list(stream_result.stream_text())

    run_responses = [message for message in run_result.all_messages() if isinstance(message, ModelResponse)]
    stream_responses = [message for message in stream_result.all_messages() if isinstance(message, ModelResponse)]

    expected_responses = snapshot(
        [
            ModelResponse(
                parts=[TextPart(content='success (no tool calls)')],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
                model_name='test',
                model_id='test:test',
                timestamp=IsNow(tz=UTC),
                provider_name='test',
                run_id=IsStr(),
                conversation_id=IsStr(),
            )
        ]
    )
    assert run_responses == expected_responses
    assert stream_responses == expected_responses


def test_call_one():
    agent = Agent()
    calls: list[str] = []

    @agent.tool_plain
    async def ret_a(x: str) -> str:
        calls.append('a')
        return f'{x}-a'

    @agent.tool_plain
    async def ret_b(x: str) -> str:  # pragma: no cover
        calls.append('b')
        return f'{x}-b'

    result = agent.run_sync('x', model=TestModel(call_tools=['ret_a']))
    assert result.output == snapshot('{"ret_a":"a-a"}')
    assert calls == ['a']


def test_call_hidden_tool_has_clear_error() -> None:
    agent = Agent(TestModel(call_tools=['hidden']))

    @agent.tool_plain(defer_loading=True)
    def hidden() -> str:  # pragma: no cover
        return 'hidden'

    with pytest.raises(
        UserError,
        match=r"Tool 'hidden' has visibility 'withheld'.*revealed.*before `TestModel` can call it",
    ):
        agent.run_sync('call hidden')


def test_call_unknown_tool_has_clear_error() -> None:
    agent = Agent(TestModel(call_tools=['missing']))

    with pytest.raises(UserError, match=r"TestModel was configured to call unknown tool 'missing'"):
        agent.run_sync('call missing')


def test_native_tool_gated_on_profile_runs() -> None:
    """A native tool gated on `TestModel`'s profile reaches the request, which runs and only records it.

    Not a VCR test: `TestModel` drives the run in-process, with no provider API to record.
    """
    model = TestModel()

    def native(ctx: RunContext) -> WebSearchTool | None:
        supported = model.profile.get('supported_native_tools', frozenset())
        return WebSearchTool() if WebSearchTool in supported else None

    agent = Agent(model, capabilities=[WebSearch(native=native, local=False)])

    result = agent.run_sync('search')

    assert result.output == snapshot('success (no tool calls)')
    assert [part.part_kind for message in result.all_messages() for part in message.parts] == snapshot(
        ['user-prompt', 'text']
    )
    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot([WebSearchTool()])


async def test_native_tool_run_stream() -> None:
    """A streamed request carrying a native tool runs and only records it.

    Not a VCR test: `TestModel` drives the run in-process, with no provider API to record.
    """
    model = TestModel()
    agent = Agent(model, capabilities=[NativeTool(WebSearchTool())])

    async with agent.run_stream('search') as result:
        assert await result.get_output() == snapshot('success (no tool calls)')

    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.native_tools == snapshot([WebSearchTool()])


def _native_addition_agent(call_tools: list[str] | Literal['all']) -> Agent:
    """An agent on a delta-native profile: reveals stay in history as `ToolAvailabilityDeltaPart`s
    and the revealed tool's visibility resolves to `'via_history'` rather than `'visible'`."""
    profile = ModelProfile(tool_deferral_mode='standalone', tool_addition_mode='with_definitions')
    agent = Agent(TestModel(profile=profile, call_tools=call_tools))

    @agent.tool_plain
    def revealer() -> ToolReturn:
        return ToolReturn(return_value='revealed', tools=['hidden'])

    @agent.tool_plain(defer_loading=True)
    def hidden() -> str:  # pragma: no cover
        return 'hidden'

    return agent


def test_native_tool_addition_profile_runs_without_crashing() -> None:
    """The delta part a native-addition profile keeps in history must not blow up usage
    estimation — it is legitimately present, not a skipped-`prepare_messages` violation."""
    result = _native_addition_agent('all').run_sync('go')

    assert result.output == snapshot(
        '{"revealer":"revealed","search_tools":{"discovered_tools":[],"message":"No matching tools found. The tools you need may not be available."}}'
    )
    assert any(
        isinstance(part, ToolAvailabilityDeltaPart)
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
    )


async def test_delta_part_without_native_profile_still_raises() -> None:
    """On the default profile (no native addition channel), a delta part in a direct
    `Model.request()` history still means `prepare_messages` was skipped — keep teaching that."""
    model = TestModel()
    messages: list[Any] = [
        ModelRequest(parts=[ToolAvailabilityDeltaPart(tools_added=['hidden'])]),
    ]
    with pytest.raises(UserError, match=r'call `model.prepare_messages\(messages\)` first'):
        await model.request(messages, None, ModelRequestParameters())


def test_revealed_via_history_tool_is_callable_in_named_mode() -> None:
    """A revealed tool whose definition travels via history is callable; replaying its history
    must not raise the misleading 'must be revealed' error on later steps."""
    history = _native_addition_agent('all').run_sync('go').all_messages()

    result = _native_addition_agent(['hidden']).run_sync('continue', message_history=history)
    assert result.output == snapshot(
        '{"revealer":"revealed","search_tools":{"discovered_tools":[],"message":"No matching tools found. The tools you need may not be available."}}'
    )


def test_custom_output_text():
    agent = Agent()
    result = agent.run_sync('x', model=TestModel(custom_output_text='custom'))
    assert result.output == snapshot('custom')
    agent = Agent(output_type=tuple[str, str])
    with pytest.raises(AssertionError, match=re.escape('Plain response not allowed, but `custom_output_text` is set.')):
        agent.run_sync('x', model=TestModel(custom_output_text='custom'))


class _TextOrStructured(BaseModel):
    a: int


TEXT_ALLOWING_OUTPUT_TYPES: dict[str, OutputSpec[str | _TextOrStructured]] = {
    'text-first': [str, _TextOrStructured],
    'text-last': [_TextOrStructured, str],
    'pipe-union': str | _TextOrStructured,
}


@pytest.mark.parametrize('output_type', TEXT_ALLOWING_OUTPUT_TYPES.values(), ids=TEXT_ALLOWING_OUTPUT_TYPES.keys())
def test_custom_output_text_text_allowing_union(output_type: OutputSpec[str | _TextOrStructured]):
    """Regression test for https://github.com/pydantic/pydantic-ai/issues/17700: an output type that also
    accepts text reaches `TestModel` as `output_mode='tool'` with `allow_text_output=True`, so
    `custom_output_text` is a valid response."""
    agent = Agent(TestModel(custom_output_text='custom'), output_type=output_type)
    assert agent.run_sync('x').output == 'custom'


@pytest.mark.parametrize('output_type', TEXT_ALLOWING_OUTPUT_TYPES.values(), ids=TEXT_ALLOWING_OUTPUT_TYPES.keys())
async def test_custom_output_text_text_allowing_union_stream(output_type: OutputSpec[str | _TextOrStructured]):
    """The same output types stream `custom_output_text` as their final output."""
    agent = Agent(TestModel(custom_output_text='custom'), output_type=output_type)
    async with agent.run_stream('x') as result:
        assert await result.get_output() == 'custom'


def test_custom_output_args():
    agent = Agent(output_type=tuple[str, str])
    result = agent.run_sync('x', model=TestModel(custom_output_args=['a', 'b']))
    assert result.output == ('a', 'b')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='x',
                        timestamp=IsNow(tz=UTC),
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
                        args={'response': ['a', 'b']},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=7),
                model_name='test',
                model_id='test:test',
                provider_name='test',
                timestamp=IsNow(tz=UTC),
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
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_custom_output_args_model():
    class Foo(BaseModel):
        foo: str
        bar: int

    agent = Agent(output_type=Foo)
    result = agent.run_sync('x', model=TestModel(custom_output_args={'foo': 'a', 'bar': 1}))
    assert result.output == Foo(foo='a', bar=1)
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='x',
                        timestamp=IsNow(tz=UTC),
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
                        args={'foo': 'a', 'bar': 1},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=6),
                model_name='test',
                model_id='test:test',
                provider_name='test',
                timestamp=IsNow(tz=UTC),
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
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_output_type():
    agent = Agent(output_type=tuple[str, str])
    result = agent.run_sync('x', model=TestModel())
    assert result.output == ('a', 'a')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[
                    UserPromptPart(
                        content='x',
                        timestamp=IsNow(tz=UTC),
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
                        args={'response': ['a', 'a']},
                        tool_call_id='pyd_ai_tool_call_id__final_result',
                        tool_kind='output',
                    )
                ],
                usage=RequestUsage(input_tokens=51, output_tokens=7),
                model_name='test',
                model_id='test:test',
                provider_name='test',
                timestamp=IsNow(tz=UTC),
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
                        timestamp=IsNow(tz=UTC),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_tool_retry():
    agent = Agent()
    call_count = 0

    @agent.tool_plain
    async def my_ret(x: int) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ModelRetry('First call failed')
        else:
            return str(x + 1)

    result = agent.run_sync('Hello', model=TestModel())
    assert call_count == 2
    assert result.output == snapshot('{"my_ret":"1"}')
    assert result.all_messages() == snapshot(
        [
            ModelRequest(
                parts=[UserPromptPart(content='Hello', timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_ret', args={'x': 0}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=51, output_tokens=4),
                model_name='test',
                model_id='test:test',
                provider_name='test',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        content='First call failed',
                        tool_name='my_ret',
                        timestamp=IsNow(tz=UTC),
                        tool_call_id=IsStr(),
                        outcome='retried',
                        retry=RetryInfo(cause='model_retry', attempt=1, max_retries=1),
                    )
                ],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[ToolCallPart(tool_name='my_ret', args={'x': 0}, tool_call_id=IsStr())],
                usage=RequestUsage(input_tokens=57, output_tokens=8),
                model_name='test',
                model_id='test:test',
                provider_name='test',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelRequest(
                parts=[ToolReturnPart(tool_name='my_ret', content='1', tool_call_id=IsStr(), timestamp=IsNow(tz=UTC))],
                timestamp=IsDatetime(),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
            ModelResponse(
                parts=[TextPart(content='{"my_ret":"1"}')],
                usage=RequestUsage(input_tokens=58, output_tokens=12),
                model_name='test',
                model_id='test:test',
                provider_name='test',
                timestamp=IsNow(tz=UTC),
                run_id=IsStr(),
                conversation_id=IsStr(),
            ),
        ]
    )


def test_output_tool_retry_error_handled():
    class OutputModel(BaseModel):
        x: int
        y: str

    agent = Agent('test', output_type=OutputModel, retries={'tools': 2, 'output': 2})

    call_count = 0

    @agent.output_validator
    def validate_output(ctx: RunContext, output: OutputModel) -> OutputModel:
        nonlocal call_count
        call_count += 1
        raise ModelRetry('Fail')

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(2\)'):
        agent.run_sync('Hello', model=TestModel())

    assert call_count == 3


@dataclasses.dataclass
class AgentRunDeps:
    run_id: int


async def test_multiple_concurrent_tool_retries():
    class OutputModel(BaseModel):
        x: int
        y: str

    agent = Agent('test', deps_type=AgentRunDeps, output_type=OutputModel, retries={'tools': 2, 'output': 2})
    retried_run_ids = set[int]()
    event = Event()

    run_ids = list(range(5))  # fire off 5 run ids that will all retry the tool before they finish

    @agent.tool
    async def tool_that_must_be_retried(ctx: RunContext[AgentRunDeps]) -> None:
        if ctx.deps.run_id not in retried_run_ids:
            retried_run_ids.add(ctx.deps.run_id)
            raise ModelRetry('Fail')
        # Won't branch if all runs happen very quickly.
        if len(retried_run_ids) == len(run_ids):  # pragma: no branch
            event.set()
        await event.wait()  # ensure a retry is done by all runs before any of them finish their flow
        return None

    await asyncio.gather(*[agent.run('Hello', model=TestModel(), deps=AgentRunDeps(run_id)) for run_id in run_ids])


def test_output_tool_retry_error_handled_with_custom_args():
    class ResultModel(BaseModel):
        x: int
        y: str

    agent = Agent('test', output_type=ResultModel, retries={'tools': 2, 'output': 2})

    with pytest.raises(UnexpectedModelBehavior, match=r'Exceeded maximum output retries \(2\)'):
        agent.run_sync('Hello', model=TestModel(custom_output_args={'foo': 'a', 'bar': 1}))


def test_json_schema_test_data():
    class NestedModel(BaseModel):
        foo: str
        bar: int

    class TestModel(BaseModel):
        my_str: str
        my_str_long: Annotated[str, MinLen(10)]
        my_str_short: Annotated[str, MaxLen(1)]
        my_int: int
        my_int_gt: Annotated[int, Gt(5)]
        my_int_ge: Annotated[int, Ge(5)]
        my_int_lt: Annotated[int, Lt(-5)]
        my_int_le: Annotated[int, Le(-5)]
        my_int_range: Annotated[int, Gt(5), Lt(15)]
        my_float: float
        my_float_gt: Annotated[float, Gt(5.0)]
        my_float_lt: Annotated[float, Lt(-5.0)]
        my_bool: bool
        my_bytes: bytes
        my_fixed_tuple: tuple[int, str]
        my_var_tuple: tuple[int, ...]
        my_list: list[str]
        my_dict: dict[str, int]
        my_set: set[str]
        my_set_min_len: Annotated[set[str], MinLen(5)]
        my_list_min_len: Annotated[list[str], MinLen(5)]
        my_lit_int: Literal[1]
        my_lit_ints: Literal[1, 2, 3]
        my_lit_str: Literal['a']
        my_lit_strs: Literal['a', 'b', 'c']
        my_any: Any
        nested: NestedModel
        union: int | list[int]
        optional: str | None
        with_example: int = Field(json_schema_extra={'examples': [1234]})
        max_len_zero: Annotated[str, MaxLen(0)]
        is_null: None
        not_required: str = 'default'

    json_schema = TestModel.model_json_schema()
    data = _JsonSchemaTestData(json_schema).generate()
    assert data == snapshot(
        {
            'my_str': 'a',
            'my_str_long': 'aaaaaaaaaa',
            'my_str_short': 'a',
            'my_int': 0,
            'my_int_gt': 6,
            'my_int_ge': 5,
            'my_int_lt': -6,
            'my_int_le': -5,
            'my_int_range': 6,
            'my_float': 0.0,
            'my_float_gt': 6.0,
            'my_float_lt': -6.0,
            'my_bool': False,
            'my_bytes': 'a',
            'my_fixed_tuple': [0, 'a'],
            'my_var_tuple': [0],
            'my_list': ['a'],
            'my_dict': {'additionalProperty': 0},
            'my_set': ['a'],
            'my_set_min_len': ['b', 'c', 'd', 'e', 'f'],
            'my_list_min_len': ['g', 'g', 'g', 'g', 'g'],
            'my_lit_int': 1,
            'my_lit_ints': 1,
            'my_lit_str': 'a',
            'my_lit_strs': 'a',
            'my_any': 'g',
            'union': 6,
            'optional': 'g',
            'with_example': 1234,
            'max_len_zero': '',
            'is_null': None,
            'nested': {'foo': 'g', 'bar': 6},
        }
    )
    TestModel.model_validate(data)


def test_json_schema_test_data_additional():
    class TestModel(BaseModel, extra='allow'):
        x: int
        additional_property: str = Field(alias='additionalProperty')

    json_schema = TestModel.model_json_schema()
    data = _JsonSchemaTestData(json_schema).generate()
    assert data == snapshot({'x': 0, 'additionalProperty': 'a', 'additionalProperty_': 'a'})
    TestModel.model_validate(data)


def test_json_schema_test_data_min_properties():
    """Properties added for `minProperties` get numbered names, so many of them take linear time and memory.

    A name a property already has is skipped, and a closed object gets only the properties it lists.
    """
    data = _JsonSchemaTestData({'type': 'object', 'minProperties': 1000}).generate()
    assert len(data) == 1000
    assert max(map(len, data)) == len('additionalProperty_1000')

    schema: JsonSchema = {
        'type': 'object',
        'properties': {'additionalProperty_1': {'type': 'integer'}},
        'required': ['additionalProperty_1'],
        'minProperties': 2,
    }
    assert list(_JsonSchemaTestData(schema).generate()) == ['additionalProperty_1', 'additionalProperty_2']

    closed: JsonSchema = {
        'type': 'object',
        'properties': {'a': {'type': 'integer'}},
        'additionalProperties': False,
        'minProperties': 2,
    }
    assert list(_JsonSchemaTestData(closed).generate()) == ['a']


def test_json_schema_test_data_min_properties_property_names():
    """Generator-level: pins the exact keys the `minProperties` fill adds, which a VCR test would not assert.

    The public-API path is covered by `test_testmodel_output_dict_literal_minlen_propertynames_valid`.
    """
    schema: JsonSchema = {
        'type': 'object',
        'minProperties': 2,
        'propertyNames': {'enum': ['r', 'b']},
        'additionalProperties': {'type': 'integer'},
    }
    assert _JsonSchemaTestData(schema).generate() == {'r': 0, 'b': 0}


def test_json_schema_test_data_min_properties_property_names_exhausted():
    """`propertyNames` with fewer keys than `minProperties` stops at the last key it can generate.

    Generator-level: through the public API this run only exhausts retries, so the stopping behavior itself
    is pinned here rather than in a VCR test.
    """
    schema: JsonSchema = {
        'type': 'object',
        'minProperties': 2,
        'propertyNames': {'enum': ['r']},
        'additionalProperties': {'type': 'integer'},
    }
    assert _JsonSchemaTestData(schema).generate() == {'r': 0}


def test_json_schema_test_data_property_names_single_add_uses_declared_keys():
    """The single-add path skips keys declared properties already use, and stops when none is left.

    Generator-level: pins which key this call site picks when declared properties occupy enum options; a
    public-API/VCR test would only assert validity, not the pick.
    """
    exhausted: JsonSchema = {
        'type': 'object',
        'required': ['r'],
        'properties': {'r': {'type': 'integer'}},
        'propertyNames': {'enum': ['r']},
        'additionalProperties': {'type': 'integer'},
    }
    assert _JsonSchemaTestData(exhausted).generate() == {'r': 0}

    optional_taken: JsonSchema = {
        'type': 'object',
        'properties': {'r': {'type': 'integer'}},
        'propertyNames': {'enum': ['r', 'b']},
        'additionalProperties': {'type': 'integer'},
    }
    assert _JsonSchemaTestData(optional_taken).generate() == {'b': 0}


def test_json_schema_test_data_property_names_const_and_legacy_fallback():
    """A `const` key schema generates its key; the cases below still keep the legacy key.

    Generator-level: pins the exact keys for the `const` kind and for a `pattern` schema, an unresolvable or
    non-str `$ref`, and a `$ref` to `true`, which a VCR test would not assert; these hand-written schemas
    cannot come from a Pydantic dict type.
    """
    const_schema: JsonSchema = {
        'type': 'object',
        'minProperties': 2,
        'propertyNames': {'const': 'r'},
        'additionalProperties': {'type': 'integer'},
    }
    assert _JsonSchemaTestData(const_schema).generate() == {'r': 0}

    legacy_cases: list[JsonSchema] = [
        {
            'type': 'object',
            'propertyNames': {'type': 'string', 'pattern': '^ad'},
            'additionalProperties': {'type': 'integer'},
        },
        {
            'type': 'object',
            'propertyNames': {'$ref': '#/nowhere'},
            'additionalProperties': {'type': 'integer'},
        },
        {
            'type': 'object',
            'propertyNames': {'$ref': '#/$defs/Key'},
            'additionalProperties': {'type': 'integer'},
            '$defs': {'Key': True},
        },
        {
            'type': 'object',
            'propertyNames': {'$ref': 123},
            'additionalProperties': {'type': 'integer'},
        },
    ]
    for schema in legacy_cases:
        assert _JsonSchemaTestData(schema).generate() == {'additionalProperty': 0}


_ENUM_KEY: JsonSchema = {'type': 'string', 'enum': ['a', 'b']}


def _mapping_schema(property_names: object, min_properties: int = 0, **defs: object) -> dict[str, Any]:
    mapping = {'type': 'object', 'propertyNames': property_names, 'additionalProperties': {'type': 'integer'}}
    if min_properties:
        mapping['minProperties'] = min_properties
    return {'type': 'object', 'properties': {'v': mapping}, 'required': ['v'], '$defs': defs}


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(_mapping_schema({'maxLength': 5}), ['a'], id='maxLength'),
        pytest.param(_mapping_schema({'minLength': 30}), ['a' * 30], id='minLength'),
        pytest.param(_mapping_schema({'maxLength': 5}, 2), ['a', 'b'], id='maxLength-minProperties'),
        pytest.param(_mapping_schema({'maxLength': 19}, 2), ['additionalProperty', 'a'], id='first-legacy-key-fits'),
        pytest.param(_mapping_schema({'maxLength': 0}), [''], id='maxLength-zero'),
        pytest.param(
            _mapping_schema({'$ref': '#/$defs/A'}, A={'$ref': '#/$defs/B'}, B=_ENUM_KEY), ['a'], id='ref-chain'
        ),
        pytest.param(_mapping_schema({'$ref': '#/$defs/S'}, S={'maxLength': 5}), ['a'], id='ref-to-maxLength'),
        pytest.param(_mapping_schema({'allOf': [_ENUM_KEY]}), ['a'], id='allOf-enum'),
        pytest.param(_mapping_schema({'allOf': [{'maxLength': 5}]}), ['a'], id='allOf-maxLength'),
        pytest.param(_mapping_schema({'anyOf': [_ENUM_KEY, {'const': 'c'}]}), ['a'], id='anyOf'),
        pytest.param(
            _mapping_schema({'anyOf': [_ENUM_KEY, {'const': 'a'}]}, 2), ['a', 'b'], id='anyOf-repeated-candidate'
        ),
        pytest.param(_mapping_schema({'anyOf': [{'maxLength': 3}, {'maxLength': 5}]}), ['a'], id='anyOf-maxLength'),
        pytest.param(
            _mapping_schema({'anyOf': [{'minLength': 0, 'maxLength': 3}, {'const': 'x'}]}, 2),
            ['a', 'b'],
            id='anyOf-minLength-zero',
        ),
        pytest.param(_mapping_schema({'oneOf': [{'const': 'a'}, {'const': 'b'}]}), ['a'], id='oneOf'),
        pytest.param(
            _mapping_schema({'type': 'string', 'oneOf': [{'const': 'a'}, {'const': 'b'}]}), ['a'], id='oneOf-type'
        ),
        pytest.param(_mapping_schema({'anyOf': [False, {'maxLength': 5}]}), ['a'], id='anyOf-false-member'),
        pytest.param(_mapping_schema(False), [], id='false'),
        pytest.param(_mapping_schema({'oneOf': [{'const': 'a'}, {'enum': ['a', 'b']}]}), ['b'], id='oneOf-overlap'),
    ],
)
def test_json_schema_test_data_property_names_keys_are_valid(schema: dict[str, Any], expected: list[str]):
    """Generator-level: checks the arguments against the raw schema, which holds shapes no dict type produces.

    A VCR test would not assert which key `TestModel` generates. The length bounds a dict type can produce are
    also covered through the public API by `test_testmodel_output_dict_constrained_str_keys`.
    """
    args = _JsonSchemaTestData(schema).generate()

    assert list(args['v']) == expected
    validator_for(schema)(schema).validate(args)


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            _mapping_schema({'anyOf': [{'const': 'c'}, {'type': 'string'}]}), ['additionalProperty'], id='anyOf'
        ),
        pytest.param(
            _mapping_schema({'maxLength': 20}, 2),
            ['additionalProperty', 'additionalProperty_1'],
            id='maxLength-minProperties',
        ),
        pytest.param(_mapping_schema(True), ['additionalProperty'], id='true'),
        pytest.param(_mapping_schema({'pattern': '^a', 'maxLength': 5}), ['additionalProperty'], id='pattern'),
        pytest.param(_mapping_schema({'minLength': 5, 'maxLength': 3}), ['additionalProperty'], id='empty-range'),
        pytest.param(_mapping_schema({'minLength': 10**30}), ['additionalProperty'], id='huge-minLength'),
        pytest.param(
            _mapping_schema({'oneOf': [{'maxLength': 10}, {'maxLength': 12}]}),
            ['additionalProperty'],
            id='oneOf-overlap-not-found',
        ),
        pytest.param(
            _mapping_schema({'allOf': [{'enum': list[str]()}]}), ['additionalProperty'], id='nested-empty-enum'
        ),
        pytest.param(
            _mapping_schema({'$ref': '#/$defs/A'}, A={'$ref': '#/$defs/A'}), ['additionalProperty'], id='cyclic-ref'
        ),
        pytest.param(
            _mapping_schema({'allOf': [{'$ref': '#/nowhere'}]}), ['additionalProperty'], id='unresolvable-ref'
        ),
        pytest.param(_mapping_schema({'allOf': [{'enum': 1}]}), ['additionalProperty'], id='malformed-enum'),
        pytest.param(_mapping_schema({'anyOf': 1, 'allOf': 1}), ['additionalProperty'], id='malformed-composition'),
        pytest.param(
            _mapping_schema({'$ref': '#/$defs/A'}, A={'anyOf': [{'$ref': '#/$defs/A'}, {'$ref': '#/$defs/A'}]}),
            ['additionalProperty'],
            id='cyclic-ref-branches',
        ),
        pytest.param(
            _mapping_schema({'allOf': [{'const': 'a'}]}, 3),
            ['a', 'additionalProperty_1', 'additionalProperty_2'],
            id='keys-exhausted',
        ),
        # No object satisfies this one; no key is generated.
        pytest.param(_mapping_schema(False, 1), [], id='false-minProperties'),
        pytest.param(_mapping_schema({'allOf': [{'enum': [1, 'b']}]}), ['b'], id='non-str-enum-value'),
        pytest.param(_mapping_schema({'maxLength': 0}, 2), ['', 'additionalProperty_1'], id='strings-exhausted'),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'v': {
                        'type': 'object',
                        'required': ['declared'],
                        'properties': {'declared': {'type': 'integer'}},
                        'propertyNames': {'maxLength': 5},
                        'additionalProperties': {'type': 'integer'},
                    }
                },
                'required': ['v'],
            },
            ['declared', 'a'],
            id='declared-property-kept',
        ),
    ],
)
def test_json_schema_test_data_property_names_pins_key_choice(schema: dict[str, Any], expected: list[str]):
    """Generator-level: pins which key is kept, which one replaces a rejected key, and when a key is dropped.

    A VCR test would not assert which key `TestModel` generates, and most of these hand-written schemas
    cannot come from a Pydantic dict type.
    """
    assert list(_JsonSchemaTestData(schema).generate()['v']) == expected


@pytest.mark.parametrize(
    'schema,limit',
    [
        pytest.param(
            _mapping_schema({'allOf': [{'anyOf': [{'const': c} for c in ('w', 'x', 'y', 'z')]}] * 2}),
            11,
            id='too-many-combinations',
        ),
        pytest.param(
            _mapping_schema(
                {'$ref': '#/$defs/A0'},
                min_properties=0,
                **{f'A{i}': {'allOf': [{'$ref': f'#/$defs/A{i + 1}'}] * 2} for i in range(8)},
                A8={'maxLength': 5},
            ),
            5,
            id='too-many-subschemas',
        ),
    ],
)
def test_json_schema_test_data_property_names_over_budget(
    schema: dict[str, Any], limit: int, monkeypatch: pytest.MonkeyPatch
):
    """Generator-level: a `propertyNames` too large to expand in full keeps the key, which only the limit shows."""
    monkeypatch.setattr('pydantic_ai.models.test._MAX_KEY_SUBSCHEMAS', limit)

    assert list(_JsonSchemaTestData(schema).generate()['v']) == ['additionalProperty']


@pytest.mark.parametrize(
    'property_names',
    [
        pytest.param({'maxLength': 5}, id='maxLength'),
        pytest.param({'maxLength': 1, 'minLength': 1}, id='single-characters'),
        pytest.param({'anyOf': [{'maxLength': 3}, {'maxLength': 5}]}, id='anyOf'),
    ],
)
def test_json_schema_test_data_property_names_many_keys(property_names: JsonSchema, monkeypatch: pytest.MonkeyPatch):
    """Generator-level: key generation work grows with the number of keys, which only a call count shows."""
    calls = 0
    str_gen = _JsonSchemaTestData._str_gen  # pyright: ignore[reportPrivateUsage]

    def counting_str_gen(self: _JsonSchemaTestData, schema: dict[str, Any]) -> str:
        nonlocal calls
        calls += 1
        return str_gen(self, schema)

    monkeypatch.setattr(_JsonSchemaTestData, '_str_gen', counting_str_gen)
    for count in (10, 60):
        calls = 0
        keys = _JsonSchemaTestData(_mapping_schema(property_names, count)).generate()['v']
        assert len(keys) == count
        assert count <= calls <= 2 * count


@pytest.mark.parametrize(
    'constraints,expected',
    [
        pytest.param(StringConstraints(max_length=5), 'a', id='max_length'),
        pytest.param(StringConstraints(min_length=30), 'a' * 30, id='min_length'),
    ],
)
def test_testmodel_output_dict_constrained_str_keys(constraints: StringConstraints, expected: str):
    agent = Agent(TestModel(), output_type=dict[Annotated[str, constraints], int])

    assert agent.run_sync('x').output == {expected: 0}


def test_json_schema_test_data_equal_inclusive_bounds():
    class TestModel(BaseModel):
        my_int_eq: Annotated[int, Ge(7), Le(7)]
        my_float_eq: Annotated[float, Ge(7.5), Le(7.5)]

    json_schema = TestModel.model_json_schema()
    data = _JsonSchemaTestData(json_schema).generate()
    assert data == snapshot({'my_int_eq': 7, 'my_float_eq': 7.5})
    TestModel.model_validate(data)


def test_json_schema_test_data_narrow_exclusive_bounds():
    """Narrow ranges with exclusive bounds must not crash or produce out-of-range values."""

    class TestModel(BaseModel):
        probability: Annotated[float, Ge(0), Lt(1)]
        strict_fraction: Annotated[float, Gt(0), Lt(1)]
        rate: Annotated[float, Gt(0.0), Le(1.0)]
        only_one: Annotated[int, Gt(0), Lt(2)]

    json_schema = TestModel.model_json_schema()
    for seed in range(3):
        data = _JsonSchemaTestData(json_schema, seed=seed).generate()
        TestModel.model_validate(data)
    assert _JsonSchemaTestData(json_schema).generate() == snapshot(
        {'probability': 0.0, 'strict_fraction': 0.5, 'rate': 0.5, 'only_one': 1}
    )


@pytest.mark.parametrize('type_', ['foo', []])
def test_gen_unknown_type(type_: str | list[str]):
    """A hand-written tool schema can name a `type` no Pydantic model emits, so this calls the generator directly.

    An empty `type` list names no type to generate from.
    """
    with pytest.raises(NotImplementedError, match=re.escape(f'Unknown type: {type_}')):
        _JsonSchemaTestData({'type': type_}).generate()


def test_json_schema_number_uses_strictest_bounds():
    class TestModel(BaseModel):
        lower: Annotated[float, Field(ge=0, gt=0.5, le=1)]
        upper: Annotated[float, Field(ge=0, le=2, lt=0.5)]

    json_schema = TestModel.model_json_schema()
    for seed in range(3):
        data = _JsonSchemaTestData(json_schema, seed=seed).generate()
        TestModel.model_validate(data)
    assert _JsonSchemaTestData(json_schema).generate() == snapshot({'lower': 0.75, 'upper': 0.0})


def test_int_uses_strictest_bounds():
    class MyOutput(BaseModel):
        lower: Annotated[int, Field(ge=0, gt=5)]
        upper: Annotated[int, Field(le=10, lt=-5)]
        both: Annotated[int, Field(ge=0, gt=5, le=100, lt=20)]

    agent = Agent(output_type=MyOutput)
    outputs = [agent.run_sync('hello', model=TestModel(seed=seed)).output for seed in range(3)]
    assert [(output.lower, output.upper, output.both) for output in outputs] == snapshot(
        [(6, -6, 6), (7, -7, 7), (8, -8, 8)]
    )


@pytest.mark.parametrize('seed', range(3))
def test_int_two_value_exclusive_set_output(seed: int) -> None:
    """A unique array needing both values of an exclusive integer range validates, as its inclusive form does."""

    class Slots(BaseModel):
        slots: Annotated[set[Annotated[int, Field(gt=0, lt=3)]], Field(min_length=2)]

    result = Agent(TestModel(seed=seed), output_type=Slots).run_sync('Give both slots')

    assert result.output.slots == {1, 2}


@pytest.mark.parametrize('seed', range(3))
def test_int_three_value_exclusive_set_output(seed: int) -> None:
    class Slots(BaseModel):
        slots: Annotated[set[Annotated[int, Field(gt=0, lt=4)]], Field(min_length=3)]

    result = Agent(TestModel(seed=seed), output_type=Slots).run_sync('Give every slot')

    assert result.output.slots == {1, 2, 3}


@pytest.mark.parametrize(
    'bounds,expected',
    [
        pytest.param(Field(gt=-7, lt=-1, multiple_of=2), {-6, -4, -2}, id='exclusive'),
        pytest.param(Field(ge=1, le=6, multiple_of=2), {2, 4, 6}, id='inclusive'),
    ],
)
def test_int_multiple_of_unique_set_output(bounds: FieldInfo, expected: set[int]) -> None:
    """A unique array needing every multiple in an integer range gets each of them once, at any seed."""

    class Slots(BaseModel):
        slots: Annotated[set[Annotated[int, bounds]], Field(min_length=3)]

    for seed in range(4):
        result = Agent(TestModel(seed=seed), output_type=Slots).run_sync('Give every multiple')
        assert result.output.slots == expected


@pytest.mark.parametrize(
    'bounds,expected',
    [
        pytest.param({'exclusiveMinimum': 0, 'exclusiveMaximum': 1}, snapshot([1, 1, 1]), id='empty'),
        pytest.param({'exclusiveMinimum': 5, 'exclusiveMaximum': 2}, snapshot([6, 2, 3]), id='contradictory'),
        pytest.param({'minimum': 1, 'maximum': 3, 'multipleOf': 5}, snapshot([1, 2, 3]), id='no_multiple'),
    ],
)
def test_int_unsatisfiable_range(bounds: dict[str, int], expected: list[int]) -> None:
    """No integer satisfies these schemas, so no value is valid, but generating must not crash.

    The pinned values are arbitrary. Pinning them shows any change to what such a schema generates.

    Calls the generator directly because argument validation would reject every value.
    """
    assert [_JsonSchemaTestData({'type': 'integer', **bounds}, seed=seed).generate() for seed in range(3)] == expected


@pytest.mark.parametrize(
    'bounds,expected',
    [
        pytest.param({'maximum': 2, 'exclusiveMaximum': True}, snapshot([0, 1, 0, 1]), id='maximum'),
        pytest.param({'exclusiveMinimum': True, 'maximum': 2}, snapshot([1, 2, 1, 2]), id='minimum'),
        pytest.param(
            {'exclusiveMinimum': True, 'maximum': 4, 'exclusiveMaximum': True, 'multipleOf': 2},
            snapshot([2, 2, 2, 2]),
            id='multiple_of',
        ),
    ],
)
def test_int_draft4_exclusive_bounds(bounds: dict[str, object], expected: list[int]) -> None:
    """A draft-4 `true` excludes the inclusive bound beside it, so no seed generates that bound.

    Pydantic never emits the boolean form, so this calls the generator directly with a hand-written schema.
    """
    schema = {'type': 'integer', 'minimum': 0, **bounds}

    assert [_JsonSchemaTestData(schema, seed=seed).generate() for seed in range(4)] == expected


def test_narrow_exclusive_bounds_tool_args():
    """An agent tool with `Field(ge=0, lt=1)`-style parameters runs without errors."""

    agent = Agent()
    calls: list[dict[str, Any]] = []

    @agent.tool_plain
    def set_sampling(temperature: Annotated[float, Field(ge=0, lt=1)]) -> str:
        calls.append({'temperature': temperature})
        return 'ok'

    agent.run_sync('hello', model=TestModel())
    assert calls == snapshot([{'temperature': 0.0}])


def test_json_schema_number_generation():
    assert _JsonSchemaTestData({'type': 'number', 'exclusiveMinimum': 0}).generate() == 1.0
    assert _JsonSchemaTestData({'type': 'number', 'exclusiveMaximum': 0}).generate() == -1.0
    assert _JsonSchemaTestData({'type': 'number'}).generate() == 0.0


@pytest.mark.parametrize(
    ('min_length', 'max_length', 'expected'),
    [
        pytest.param(3, 3, snapshot(['aaa', '~~~', 'aba', 'bcb', '~}~']), id='fixed'),
        pytest.param(None, 1, snapshot(['a', '~', 'a', 'b', '~']), id='max-only'),
        pytest.param(2, 3, snapshot(['aa', '~~', 'ab', 'bc', '~}']), id='range'),
    ],
)
def test_string_length_bounds_at_high_seeds(min_length: int | None, max_length: int, expected: list[str]):
    """Regression test for #18209: from seed `len(_chars)` the character a string is built from is itself two characters."""

    class Currency(BaseModel):
        code: str = Field(min_length=min_length, max_length=max_length)

    base = len(_chars)
    outputs = [
        Agent(TestModel(seed=seed), output_type=Currency).run_sync('currency').output.code
        for seed in (0, base - 1, base, base + 1, base * base - 1)
    ]
    assert outputs == expected


@pytest.mark.parametrize(
    ('min_length', 'max_length', 'length'),
    [
        pytest.param(2, 2, 2, id='fixed'),
        pytest.param(None, 1, 1, id='max-only'),
        pytest.param(2, 3, 2, id='range'),
    ],
)
def test_string_length_bounds_keep_seeds_distinct(min_length: int | None, max_length: int, length: int):
    """Every seed keeps to the bounds, and gets its own string as far as the length allows.

    A unit test, as this many seeds are too slow to run through an agent.
    """
    code: dict[str, object] = {'type': 'string', 'maxLength': max_length}
    if min_length is not None:
        code['minLength'] = min_length
    schema: dict[str, object] = {'type': 'object', 'required': ['code'], 'properties': {'code': code}}
    codes: list[str] = [_JsonSchemaTestData(schema, seed=seed).generate()['code'] for seed in range(len(_chars) ** 2)]
    assert {len(value) for value in codes} == {length}
    assert len(set(codes[: len(_chars) ** length])) == len(_chars) ** length


def test_string_length_bounds_that_contradict_each_other():
    """No string satisfies `minLength` above `maxLength`, so `minLength` wins."""
    calls: list[str] = []

    def set_code(code: str) -> str:
        calls.append(code)
        return 'ok'

    schema: dict[str, object] = {
        'type': 'object',
        'required': ['code'],
        'properties': {'code': {'type': 'string', 'minLength': 3, 'maxLength': 2}},
    }
    tool = Tool.from_schema(set_code, name='set_code', description=None, json_schema=schema)
    Agent(TestModel(seed=94), tools=[tool]).run_sync('currency')

    assert calls == snapshot(['aaaaaa'])


@pytest.mark.parametrize(
    ('min_length', 'max_length', 'seed', 'expected'),
    [
        pytest.param(None, 1, len(_chars), 'a', id='max-length-high-seed'),
        pytest.param(None, 0, 0, '', id='max-length-zero'),
        pytest.param(3, None, 0, 'aaa', id='min-length'),
        pytest.param(0, None, 0, 'a', id='min-length-zero'),
    ],
)
def test_untyped_argument_keeps_to_length_bounds(
    min_length: int | None, max_length: int | None, seed: int, expected: str
):
    """A schema without a `type`, as an `Any` field produces, is filled with a string that fits."""

    class Currency(BaseModel):
        code: Any = Field(min_length=min_length, max_length=max_length)

    result = Agent(TestModel(seed=seed), output_type=Currency).run_sync('currency')
    assert result.output.code == expected


@pytest.mark.parametrize(
    'code_schema',
    [
        pytest.param({'minLength': 2.5}, id='untyped'),
        pytest.param({'type': 'string', 'minLength': 2.5}, id='string'),
    ],
)
def test_fractional_min_length_is_rounded_up(code_schema: dict[str, object]):
    calls: list[str] = []

    def set_code(code: str) -> str:
        calls.append(code)
        return 'ok'

    schema: dict[str, object] = {'type': 'object', 'required': ['code'], 'properties': {'code': code_schema}}
    tool = Tool.from_schema(set_code, name='set_code', description=None, json_schema=schema)
    Agent(TestModel(), tools=[tool]).run_sync('currency')

    assert calls == ['aaa']


@pytest.mark.parametrize(
    ('annotation', 'seed', 'expected'),
    [
        pytest.param(Annotated[str | int, Field(max_length=1)], len(_chars), snapshot('a'), id='union-max-length'),
        pytest.param(Annotated[str | int, Field(min_length=3)], 0, snapshot('aaa'), id='union-min-length'),
        pytest.param(Annotated[str, Field(max_length=0)], 0, snapshot(''), id='max-length-zero'),
        pytest.param(
            Annotated[str, Field(max_length=1, json_schema_extra={'format': 'email'})],
            len(_chars),
            snapshot('a'),
            id='format-longer-than-max-length',
        ),
    ],
)
def test_string_length_bounds_reach_every_string(annotation: TypeForm[object], seed: int, expected: str):
    currency = create_model('Currency', code=(annotation, ...))

    output = Agent(TestModel(seed=seed), output_type=currency).run_sync('currency').output
    assert output.model_dump() == {'code': expected}


def test_chars_wrap():
    class TestModel(BaseModel):
        a: Annotated[set[str], MinLen(4)]

    json_schema = TestModel.model_json_schema()
    data = _JsonSchemaTestData(json_schema, seed=len(_chars) - 2).generate()
    assert data == snapshot({'a': ['}', '~', 'aa', 'ab']})


def test_prefix_unique():
    json_schema = {
        'type': 'array',
        'uniqueItems': True,
        'prefixItems': [{'type': 'string'}, {'type': 'string'}],
    }
    data = _JsonSchemaTestData(json_schema).generate()
    assert data == snapshot(['a', 'b'])


def test_max_items():
    json_schema = {
        'type': 'array',
        'items': {'type': 'string'},
        'maxItems': 0,
    }
    data = _JsonSchemaTestData(json_schema).generate()
    assert data == snapshot([])


@pytest.mark.parametrize('const', ['', False, 0, None])
def test_json_schema_test_data_falsy_const(const: Any) -> None:
    schema = {
        'type': 'object',
        'required': ['value'],
        'properties': {'value': {'const': const}},
    }

    assert _JsonSchemaTestData(schema).generate() == {'value': const}


def test_falsy_const_tool_args() -> None:
    """Regression test for #7629: falsy JSON Schema `const` values must be generated as-is."""

    agent = Agent()
    calls: list[dict[str, Any]] = []

    @agent.tool_plain
    def my_tool(empty: Literal[''], flag: Literal[False], zero: Literal[0]) -> str:
        calls.append({'empty': empty, 'flag': flag, 'zero': zero})
        return 'ok'

    agent.run_sync('hello', model=TestModel())
    assert calls == snapshot([{'empty': '', 'flag': False, 'zero': 0}])


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param(
            {
                'type': 'object',
                'properties': {'from': True, 'to': {'$ref': '#/properties/from'}},
                'required': ['to'],
            },
            id='ref',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'from': False, 'to': {'oneOf': [{'$ref': '#/properties/from'}], 'required': ['kind']}},
                'required': ['to'],
            },
            id='one-of-with-required',
        ),
    ],
)
def test_json_pointer_ref_to_boolean_schema(schema: dict[str, Any]) -> None:
    """A local JSON-pointer `$ref` to a boolean schema generates the same placeholder as the boolean itself."""
    calls: list[dict[str, Any]] = []

    def my_tool(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    tool = Tool.from_schema(my_tool, name='my_tool', description='d', json_schema=schema)
    Agent(TestModel(), tools=[tool]).run_sync('hello')
    assert calls == [{'to': 'a'}]


@pytest.mark.parametrize(
    'name,ref,expected',
    [
        pytest.param(
            'from',
            '#/properties/from',
            snapshot([{'from': {'street': 'a', 'city': 'a'}, 'to': {'street': 'a', 'city': 'a'}}]),
            id='plain',
        ),
        pytest.param(
            'from address',
            '#/properties/from%20address',
            snapshot([{'from address': {'street': 'a', 'city': 'a'}, 'to': {'street': 'a', 'city': 'a'}}]),
            id='percent-encoded',
        ),
    ],
)
def test_json_pointer_ref_tool_args(name: str, ref: str, expected: list[dict[str, dict[str, str]]]) -> None:
    """A local JSON-pointer `$ref` is followed like a `$defs` one when generating tool arguments.

    The MCP TypeScript SDK sends this shape for a zod v3 tool `{ from: Address, to: Address }`: the reused
    subschema points at its first occurrence instead of `$defs`.
    """
    address = {
        'type': 'object',
        'properties': {'street': {'type': 'string'}, 'city': {'type': 'string'}},
        'required': ['street', 'city'],
        'additionalProperties': False,
    }
    calls: list[dict[str, Any]] = []

    def ship_order(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'shipped'

    tool = Tool.from_schema(
        ship_order,
        name='ship_order',
        description=None,
        json_schema={
            'type': 'object',
            'properties': {name: address, 'to': {'$ref': ref}},
            'required': [name, 'to'],
            'additionalProperties': False,
        },
    )

    Agent(TestModel(), tools=[tool]).run_sync('hello')
    assert calls == expected


@pytest.mark.parametrize(
    'schema,expected',
    [
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'$ref': '#/$defs/Pet'}},
                'required': ['v'],
                '$defs': {
                    'Pet': {
                        'properties': {'petType': {'type': 'string'}},
                        'required': ['petType'],
                        'discriminator': {'propertyName': 'petType'},
                        'oneOf': [{'$ref': '#/$defs/Cat'}],
                    },
                    'Cat': {
                        'allOf': [
                            {'$ref': '#/$defs/Pet'},
                            {'type': 'object', 'properties': {'meow': {'type': 'boolean'}}},
                        ]
                    },
                },
            },
            snapshot({'v': {'petType': 'a'}}),
            id='subtype-merges-parent-reached-by-ref',
        ),
        pytest.param(
            {
                '$ref': '#/$defs/A',
                '$defs': {
                    'A': {
                        'type': 'object',
                        'properties': {'p': {'type': 'integer'}},
                        'required': ['p'],
                        'anyOf': [{'allOf': [{'$ref': '#/$defs/A'}]}],
                    }
                },
            },
            snapshot({'p': 0}),
            id='self-referencing-any-of',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/%41'}]}},
                'required': ['v'],
                '$defs': {
                    'A': {
                        'type': 'object',
                        'properties': {'n': {'allOf': [{'$ref': '#/$defs/A'}]}},
                        'required': ['n'],
                    }
                },
            },
            snapshot({'v': 'a'}),
            id='encoded-member-into-self-requiring-definition',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/%41'}]}},
                'required': ['v'],
                '$defs': {
                    'A': {
                        'type': 'object',
                        'properties': {'n': {'$ref': '#/$defs/missing'}},
                        'required': ['n'],
                    }
                },
            },
            snapshot({'v': 'a'}),
            id='encoded-member-into-dangling-ref',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/%41'}]}},
                'required': ['v'],
                '$defs': {'A': {'type': 'file'}},
            },
            snapshot({'v': 'a'}),
            id='encoded-member-into-unknown-type',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/%41'}]}},
                'required': ['v'],
                '$defs': {
                    'A': {'type': 'object', 'properties': {'p': {'type': 'integer'}}, 'required': ['p']},
                },
            },
            snapshot({'v': {'p': 0}}),
            id='encoded-member-resolves',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {
                    'tags': {'type': 'array', 'items': {'type': 'string'}, 'uniqueItems': True, 'minItems': 1},
                    'v': {'allOf': [{'$ref': '#/$defs/%41'}]},
                },
                'required': ['tags', 'v'],
                '$defs': {'A': {'type': 'file'}},
            },
            snapshot({'tags': ['a'], 'v': 'b'}),
            id='seed-restored-before-fallback',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/a%FFb'}]}},
                'required': ['v'],
                '$defs': {
                    'a%FFb': {
                        'type': 'array',
                        'items': {'allOf': [{'$ref': '#/%24defs/a%FFb'}]},
                        'minItems': 1,
                    }
                },
            },
            snapshot({'v': ['a']}),
            id='encoded-cycle',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/a%20b'}]}},
                'required': ['v'],
                '$defs': {
                    'a b': {
                        'type': 'object',
                        'properties': {'p': {'allOf': [{'$ref': '#/$defs/a%20b'}]}},
                        'required': ['p'],
                    }
                },
            },
            snapshot({'v': 'a'}),
            id='encoded-self-referencing-all-of',
        ),
        pytest.param(
            {
                'type': 'object',
                'allOf': [{'$ref': '#/$defs/Base'}],
                'properties': {
                    'child': {'$ref': '#/$defs/Base'},
                    'other': {'allOf': [{'$ref': '#/$defs/Base'}]},
                },
                'required': ['child', 'other'],
                '$defs': {
                    'Base': {
                        'type': 'object',
                        'properties': {'id': {'type': 'integer'}},
                        'required': ['id'],
                    }
                },
            },
            snapshot({'id': 0, 'child': {'id': 0}, 'other': {'id': 0}}),
            id='definition-merged-and-referenced',
        ),
        pytest.param(
            {
                'type': 'object',
                'properties': {'v': {'allOf': [{'$ref': '#/$defs/B'}]}},
                'required': ['v'],
                '$defs': {
                    'B': {'allOf': [{'type': 'object', 'properties': {'x': {'type': 'string'}}, 'required': ['x']}]}
                },
            },
            snapshot({'v': {'x': 'a'}}),
            id='nested-all-of-in-definition',
        ),
    ],
)
def test_json_schema_test_data_output(schema: JsonSchema, expected: dict[str, Any]) -> None:
    """Generated values for schemas that complete on `main` stay what `main` generates, unless a decoded `$ref` resolves.

    A `$ref` that resolves only once its `%XX` escapes are decoded can lead into a cycle, a dangling `$ref` or a
    definition that cannot generate. Generation then reads every `$ref` as written, which is `main`'s reading, so
    these schemas keep `main`'s values: an `allOf` member whose `$ref` `main` could not resolve is skipped, and a
    subtype that merges a parent reached by `$ref` keeps the parent's properties. Where the decoded reading
    generates, the member merges.

    Unit test: generation is exercised directly, since no recorded request is involved and a tool run would only add the agent loop around the same call.
    """
    assert _JsonSchemaTestData(schema).generate() == expected


def test_list_form_items_tool_args() -> None:
    """A tool schema spelling a tuple as a draft-7 `items` list gets one generated value per element, up to `maxItems`.

    `zod-to-json-schema`, which the MCP TypeScript SDK uses for zod v3 tool schemas, emits this shape.
    When the schema also has `prefixItems`, those are generated instead of the list.
    """
    calls: list[dict[str, Any]] = []

    def pair_tool(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    schema = {
        'type': 'object',
        'properties': {
            'pair': {'type': 'array', 'minItems': 2, 'maxItems': 2, 'items': [{'type': 'string'}, {'type': 'integer'}]},
            'head': {'type': 'array', 'maxItems': 1, 'items': [{'type': 'string'}, {'type': 'integer'}]},
            'prefixed': {
                'type': 'array',
                'prefixItems': [{'type': 'string'}],
                'items': [{'type': 'integer'}, {'type': 'integer'}],
            },
        },
        'required': ['pair', 'head', 'prefixed'],
    }
    tool = Tool.from_schema(pair_tool, name='pair_tool', description='Takes a pair.', json_schema=schema)
    Agent(TestModel(), tools=[tool]).run_sync('hello')
    assert calls == snapshot([{'pair': ['a', 0], 'head': ['a'], 'prefixed': ['a']}])


def test_prefix_items_max_items_tool_args() -> None:
    """`prefixItems` longer than `maxItems` is cut to `maxItems`, but never below `minItems`."""
    calls: list[dict[str, Any]] = []

    def head_tool(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    schema = {
        'type': 'object',
        'properties': {
            'head': {'type': 'array', 'maxItems': 1, 'prefixItems': [{'type': 'string'}, {'type': 'integer'}]},
            'floor': {
                'type': 'array',
                'minItems': 2,
                'maxItems': 1,
                'prefixItems': [{'type': 'string'}, {'type': 'integer'}],
            },
        },
        'required': ['head', 'floor'],
    }
    tool = Tool.from_schema(head_tool, name='head_tool', description='Takes a head.', json_schema=schema)
    Agent(TestModel(), tools=[tool]).run_sync('hello')
    assert calls == snapshot([{'head': ['a'], 'floor': ['a', 0]}])


def test_boolean_schema_tool_args() -> None:
    """A `true` subschema, which constrains nothing, is generated like a schema without a `type`."""
    calls: list[dict[str, Any]] = []

    def any_tool(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    schema = {
        'type': 'object',
        'properties': {'anything': True, 'pair': {'type': 'array', 'items': [True, {'type': 'integer'}]}},
        'required': ['anything', 'pair'],
    }
    tool = Tool.from_schema(any_tool, name='any_tool', description='Takes anything.', json_schema=schema)
    Agent(TestModel(), tools=[tool]).run_sync('hello')
    assert calls == snapshot([{'anything': 'a', 'pair': ['a', 0]}])


def test_int_hand_written_bounds_tool_args() -> None:
    """Integer arguments are integers inside the unusual bounds a hand-written tool schema can carry.

    Pydantic never emits a fractional, infinite, null or draft-4 boolean bound for an `int` field.
    """
    calls: list[dict[str, Any]] = []

    def bounded_tool(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    properties = {
        'collapsed': {'type': 'integer', 'minimum': 1, 'maximum': 1, 'exclusiveMinimum': 0.5},
        'narrow': {'type': 'integer', 'minimum': 0, 'maximum': 1, 'exclusiveMinimum': 0.5},
        'exclusive': {'type': 'integer', 'exclusiveMinimum': 0.5},
        'inclusive_lower': {'type': 'integer', 'minimum': 2.5},
        'inclusive_upper': {'type': 'integer', 'maximum': -2.5},
        'unbounded': {'type': 'integer', 'minimum': 0, 'maximum': float('inf')},
        'null_bound': {'type': 'integer', 'minimum': None, 'maximum': 3},
        'draft4_exclusive': {'type': 'integer', 'minimum': -5, 'maximum': 0, 'exclusiveMinimum': False},
        'huge': {'type': 'integer', 'minimum': 0, 'maximum': 10**400},
        # Pydantic rejects a fractional `multipleOf` on an `int`. Its integer multiples here are those of 3.
        'fractional_step': {
            'type': 'array',
            'uniqueItems': True,
            'minItems': 3,
            'items': {'type': 'integer', 'minimum': 1, 'maximum': 9, 'multipleOf': 1.5},
        },
        'fractional_step_lower_only': {'type': 'integer', 'minimum': 4, 'multipleOf': 1.5},
        # Every integer is a multiple of `0.1`, though the float `0.1` is not exactly a tenth.
        'decimal_step': {
            'type': 'array',
            'uniqueItems': True,
            'minItems': 5,
            'items': {'type': 'integer', 'minimum': 0, 'maximum': 10, 'multipleOf': 0.1},
        },
    }
    schema = {'type': 'object', 'properties': properties, 'required': list(properties)}
    tool = Tool.from_schema(
        bounded_tool, name='bounded_tool', description='Takes bounded integers.', json_schema=schema
    )
    Agent(TestModel(), tools=[tool]).run_sync('hello')
    assert calls == snapshot(
        [
            {
                'collapsed': 1,
                'narrow': 1,
                'exclusive': 1,
                'inclusive_lower': 3,
                'inclusive_upper': -3,
                'unbounded': 0,
                'null_bound': 3,
                'draft4_exclusive': -5,
                'huge': 0,
                'fractional_step': [3, 6, 9],
                'fractional_step_lower_only': 6,
                'decimal_step': [3, 4, 5, 6, 7],
            }
        ]
    )


@pytest.mark.parametrize(
    'seed,expected',
    [
        (0, snapshot({'nullable': 'a', 'null_first': None, 'multi': 3, 'list': [0], 'obj': {'x': False}})),
        (1, snapshot({'nullable': None, 'null_first': 'b', 'multi': 'bb', 'list': None, 'obj': None})),
    ],
)
def test_tool_type_list_args(seed: int, expected: dict[str, object]) -> None:
    """The seed picks one member of a JSON Schema `type` list, as it picks an `anyOf` member.

    The picked type keeps the sibling keywords (`minimum`, `minLength`, `items`, `properties`), and type lists
    nested under `items` and an object property are generated the same way. `TestModel` makes no provider
    request, so there is nothing to record.
    """
    calls: list[dict[str, object]] = []

    def lookup(**kwargs: object) -> str:
        calls.append(kwargs)
        return 'ok'

    schema: dict[str, object] = {
        'type': 'object',
        'properties': {
            'nullable': {'type': ['string', 'null']},
            'null_first': {'type': ['null', 'string']},
            'multi': {'type': ['integer', 'string'], 'minimum': 3, 'minLength': 2},
            'list': {'type': ['array', 'null'], 'minItems': 1, 'items': {'type': ['integer', 'null']}},
            'obj': {
                'type': ['object', 'null'],
                'properties': {'x': {'type': ['boolean', 'null']}},
                'required': ['x'],
            },
        },
        'required': ['nullable', 'null_first', 'multi', 'list', 'obj'],
    }
    tool = Tool.from_schema(lookup, name='lookup', description='Look something up.', json_schema=schema)
    Agent(TestModel(seed=seed), tools=[tool]).run_sync('hello')

    assert calls == [expected]


@pytest.mark.parametrize(
    'content',
    [
        AudioUrl(url='https://example.com'),
        ImageUrl(url='https://example.com'),
        VideoUrl(url='https://example.com'),
        BinaryContent(data=b'', media_type='image/png'),
    ],
)
def test_different_content_input(content: AudioUrl | VideoUrl | ImageUrl | BinaryContent):
    agent = Agent()
    result = agent.run_sync(['x', content], model=TestModel(custom_output_text='custom'))
    assert result.output == snapshot('custom')
    assert result.usage == snapshot(RunUsage(requests=1, input_tokens=51, output_tokens=1))


def test_int_inclusive_upper_bound_reachable():
    """Integer ranges reach their ceiling, whether their bounds are inclusive or exclusive."""

    class MyOutput(BaseModel):
        integer: Annotated[int, Field(ge=2, le=5)]
        integer_float_bounds: Annotated[int, Field(ge=2.0, le=5.0)]
        exclusive_minimum: Annotated[int, Field(ge=2, gt=1, le=5)]
        exclusive_integer: Annotated[int, Field(ge=2, le=5, lt=5)]
        number: Annotated[float, Field(ge=2, le=5)]

    agent = Agent(output_type=MyOutput)
    outputs = [agent.run_sync('hello', model=TestModel(seed=seed)).output for seed in range(4)]

    assert [
        (
            output.integer,
            output.integer_float_bounds,
            output.exclusive_minimum,
            output.exclusive_integer,
            output.number,
        )
        for output in outputs
    ] == snapshot([(2, 2, 2, 2, 2.0), (3, 3, 3, 3, 3.0), (4, 4, 4, 4, 4.0), (5, 5, 5, 2, 2.0)])

    def generated_values(minimum: float, maximum: float, seeds: list[int]) -> list[Any]:
        schema = {
            'type': 'object',
            'required': ['value'],
            'properties': {'value': {'type': 'integer', 'minimum': minimum, 'maximum': maximum}},
        }
        return [_JsonSchemaTestData(schema, seed=seed).generate()['value'] for seed in seeds]

    assert generated_values(2.5, 5.5, list(range(4))) == [3, 4, 5, 3]
    assert generated_values(2.0, 5.5, list(range(5))) == [2, 3, 4, 5, 2]
    assert generated_values(0.0, 1e20, [10**20]) == [10**20]


class Cat(BaseModel):
    kind: Literal['cat']
    name: str


class Dog(BaseModel):
    kind: Literal['dog']
    breed: str


Discriminated = Annotated[Cat | Dog, Field(discriminator='kind')]


def test_tool_output_oneof_discriminated_union():
    outputs = [
        Agent(model=TestModel(seed=seed), output_type=ToolOutput(Discriminated)).run_sync('hello').output
        for seed in (0, 1)
    ]

    assert outputs == snapshot([Cat(kind='cat', name='a'), Dog(kind='dog', breed='b')])


def test_function_tool_oneof_discriminated_union_arg():
    received: list[Cat | Dog] = []

    agent = Agent(model=TestModel())

    @agent.tool_plain
    def pet_name(pet: Discriminated) -> str:
        received.append(pet)
        return pet.kind

    agent.run_sync('hello')

    assert received == snapshot([Cat(kind='cat', name='a')])


class DefaultedCat(BaseModel):
    kind: Literal['cat'] = 'cat'
    color: Literal['black']


class DefaultedDog(BaseModel):
    kind: Literal['dog'] = 'dog'
    breed: str


def test_tool_output_oneof_discriminated_union_defaulted_tag():
    """Pydantic leaves a defaulted tag out of `required`, but validation needs it to pick the member."""
    agent = Agent(
        model=TestModel(),
        output_type=ToolOutput(Annotated[DefaultedCat | DefaultedDog, Field(discriminator='kind')]),
    )

    result = agent.run_sync('hello')

    assert result.output == snapshot(DefaultedCat(color='black'))


class WhiteCat(BaseModel):
    kind: Literal['cat'] = 'cat'
    color: Literal['white']


def cat_color(cat: DefaultedCat | WhiteCat | dict[str, str]) -> str:
    return cat['color'] if isinstance(cat, dict) else cat.color


CatsByColor = Annotated[DefaultedCat | WhiteCat, Field(discriminator='color')]
CatsByCallable = Annotated[
    Annotated[DefaultedCat, Tag('black')] | Annotated[WhiteCat, Tag('white')], Discriminator(cat_color)
]


def test_tool_output_oneof_nested_discriminated_union_defaulted_tag():
    """The outer tag must reach the member the inner union picks."""
    agent = Agent(
        model=TestModel(),
        output_type=ToolOutput(Annotated[CatsByColor | DefaultedDog, Field(discriminator='kind')]),
    )

    result = agent.run_sync('hello')

    assert result.output == snapshot(DefaultedCat(color='black'))


def test_tool_output_oneof_nested_callable_discriminator_defaulted_tag():
    """A callable `Discriminator` emits `oneOf` with no `discriminator` keyword, but still passes the outer tag on."""
    agent = Agent(
        model=TestModel(),
        output_type=ToolOutput(Annotated[CatsByCallable | DefaultedDog, Field(discriminator='kind')]),
    )

    result = agent.run_sync('hello')

    assert result.output == snapshot(DefaultedCat(color='black'))


@pytest.mark.parametrize(
    'discriminator', [pytest.param({}, id='absent'), pytest.param({'discriminator': 'value'}, id='swagger-2-string')]
)
def test_structured_dict_oneof_without_discriminator(discriminator: dict[str, str]):
    """A `oneOf` without an OpenAPI `discriminator` object picks a member like `anyOf`."""
    agent = Agent(
        model=TestModel(),
        output_type=StructuredDict(
            {
                'type': 'object',
                'properties': {'value': {'oneOf': [{'type': 'integer'}, {'type': 'string'}], **discriminator}},
                'required': ['value'],
            }
        ),
    )

    result = agent.run_sync('hello')

    assert result.output == snapshot({'value': 0})


def test_structured_dict_oneof_boolean_member():
    """A boolean subschema in `oneOf` has no structure to generate from, so `TestModel` writes a character."""
    agent = Agent(
        model=TestModel(),
        output_type=StructuredDict(
            {
                'type': 'object',
                'properties': {'value': {'oneOf': [True, {'type': 'integer'}]}},
                'required': ['value'],
            }
        ),
    )

    result = agent.run_sync('hello')

    assert result.output == snapshot({'value': 'a'})


def test_structured_dict_oneof_beside_type():
    """A `oneOf` beside a `type` only narrows it, so the `type` drives generation."""
    agent = Agent(
        model=TestModel(),
        output_type=StructuredDict(
            {
                'type': 'object',
                'properties': {'a': {'type': 'integer'}, 'b': {'type': 'string'}, 'c': {'type': 'string'}},
                'required': ['a'],
                'oneOf': [{'required': ['b']}, {'required': ['c']}],
            }
        ),
    )

    result = agent.run_sync('hello')

    assert result.output == snapshot({'a': 0})


def _get_city(city: str, country: str) -> str:
    return f'{city}, {country}'


def _get_weather(city: str, days: int) -> str:
    return f'sunny in {city} for {days} days'


class _City(BaseModel):
    city: str
    country: str


@dataclasses.dataclass(frozen=True)
class UsageCase:
    id: str
    response_usages: list[RequestUsage]
    total: RunUsage
    tools: tuple[Callable[..., str], ...] = ()
    output_type: type[str] | type[_City] = str
    custom_output_text: str | None = None


USAGE_CASES = [
    UsageCase(
        id='text',
        response_usages=snapshot([RequestUsage(input_tokens=51, output_tokens=4)]),
        total=snapshot(RunUsage(input_tokens=51, output_tokens=4, requests=1)),
    ),
    UsageCase(
        id='one_tool',
        tools=(_get_city,),
        response_usages=snapshot(
            [RequestUsage(input_tokens=51, output_tokens=7), RequestUsage(input_tokens=53, output_tokens=12)]
        ),
        total=snapshot(RunUsage(input_tokens=104, output_tokens=19, requests=2, tool_calls=1)),
    ),
    UsageCase(
        id='two_tools',
        tools=(_get_city, _get_weather),
        response_usages=snapshot(
            [RequestUsage(input_tokens=51, output_tokens=13), RequestUsage(input_tokens=59, output_tokens=25)]
        ),
        total=snapshot(RunUsage(input_tokens=110, output_tokens=38, requests=2, tool_calls=2)),
    ),
    UsageCase(
        id='output_tool',
        output_type=_City,
        response_usages=snapshot([RequestUsage(input_tokens=51, output_tokens=7)]),
        total=snapshot(RunUsage(input_tokens=51, output_tokens=7, requests=1)),
    ),
    UsageCase(
        id='text_with_delimiters',
        custom_output_text='Paris, France.',
        response_usages=snapshot([RequestUsage(input_tokens=51, output_tokens=3)]),
        total=snapshot(RunUsage(input_tokens=51, output_tokens=3, requests=1)),
    ),
]


@pytest.mark.parametrize('case', [pytest.param(case, id=case.id) for case in USAGE_CASES])
async def test_usage_consistent_across_run_modes(case: UsageCase):
    """Regression test for #11854: streamed `TestModel` usage equals `run()` usage, per response and in total."""
    agent = Agent(TestModel(custom_output_text=case.custom_output_text), output_type=case.output_type, tools=case.tools)
    usages: dict[str, tuple[list[RequestUsage], RunUsage]] = {}

    run_result = await agent.run('hello')
    usages['run'] = ([m.usage for m in run_result.all_messages() if isinstance(m, ModelResponse)], run_result.usage)

    async with agent.run_stream('hello') as stream_result:
        await stream_result.get_output()
    usages['run_stream'] = (
        [m.usage for m in stream_result.all_messages() if isinstance(m, ModelResponse)],
        stream_result.usage,
    )

    async with agent.run_stream_events('hello') as event_stream:
        async for event in event_stream:
            if isinstance(event, AgentRunResultEvent):
                usages['run_stream_events'] = (
                    [m.usage for m in event.result.all_messages() if isinstance(m, ModelResponse)],
                    event.result.usage,
                )

    async with agent.iter('hello') as agent_run:
        async for node in agent_run:
            if Agent.is_model_request_node(node):
                async with node.stream(agent_run.ctx) as request_stream:
                    async for _ in request_stream:
                        pass
    assert agent_run.result is not None
    usages['iter_node_stream'] = (
        [m.usage for m in agent_run.result.all_messages() if isinstance(m, ModelResponse)],
        agent_run.result.usage,
    )

    run_response_usages, run_total = usages['run']
    assert run_response_usages == case.response_usages
    assert run_total == case.total
    assert usages == dict.fromkeys(['run', 'run_stream', 'run_stream_events', 'iter_node_stream'], usages['run'])


class _Inner(BaseModel):
    x: int


class _Tree(BaseModel):
    children: list[_Tree] = []


class _Color(Enum):
    RED = 'r'
    BLUE = 'b'


TEST_MODEL_TYPES: dict[str, TypeForm[object]] = {
    'int': int,
    'int_multiple_of': Annotated[int, Field(multiple_of=7)],
    'int_multiple_of_bounded': Annotated[int, Field(multiple_of=7, ge=10, le=30)],
    'int_exclusive_bounds': Annotated[int, Field(gt=3, lt=6)],
    'float_multiple_of': Annotated[float, Field(multiple_of=0.5, gt=1)],
    'float_exclusive_bounds': Annotated[float, Field(gt=0.1, lt=0.2)],
    'decimal': Decimal,
    'str_length': Annotated[str, Field(min_length=2, max_length=3)],
    'str_pattern': Annotated[str, Field(pattern=r'^\d{3}$')],
    'email': EmailStr,
    'url': AnyUrl,
    'uuid': UUID,
    'datetime': datetime,
    'date': date,
    'time': time,
    'timedelta': timedelta,
    'ipv4': IPv4Address,
    'ipv6': IPv6Address,
    'bytes': bytes,
    'secret': SecretStr,
    'dict_min_length': Annotated[dict[str, int], Field(min_length=2)],
    'dict_max_length_0': Annotated[dict[str, int], Field(max_length=0)],
    'list_length': Annotated[list[int], Field(min_length=2, max_length=3)],
    'set': set[int],
    'frozenset_min_length': Annotated[frozenset[int], Field(min_length=2)],
    'tuple': tuple[int, str],
    'tuple_variadic': tuple[int, ...],
    'literal': Literal['a', 'b'],
    'enum': _Color,
    'optional': int | None,
    'union': int | str,
    'model': _Inner,
    'recursive_model': _Tree,
    'list_of_models': list[_Inner],
    'bool': bool,
    'none': None,
}
"""Field types whose Pydantic schemas `TestModel` has to generate valid arguments for."""

_LEAF: JsonSchema = {'type': 'string', 'minLength': 1}

TEST_MODEL_SCHEMAS: dict[str, JsonSchema] = {
    'allOf': {'allOf': [{'type': 'integer', 'minimum': 3}]},
    'allOf-ref': {'allOf': [{'$ref': '#/$defs/Leaf'}], 'description': 'A leaf'},
    'allOf-properties': {'allOf': [{'type': 'object', 'properties': {'a': _LEAF}, 'required': ['a']}]},
    'allOf-boolean': {'allOf': [True, {'type': 'integer'}]},
    'allOf-ref-to-boolean': {'allOf': [{'$ref': '#/$defs/Flag'}, {'type': 'integer'}]},
    'allOf-ref-to-ref': {'type': 'string', 'allOf': [{'$ref': '#/$defs/Alias'}]},
    'allOf-anyOf': {'type': 'string', 'allOf': [{'anyOf': [{'type': 'string'}, {'type': 'integer'}]}]},
    'allOf-repeated-bound': {'allOf': [{'type': 'integer', 'minimum': -10}, {'type': 'integer', 'minimum': 0}]},
    'allOf-repeated-property': {
        'allOf': [
            {'type': 'object', 'properties': {'a': {'type': 'integer', 'minimum': -10}}, 'required': ['a']},
            {'properties': {'a': {'type': 'integer', 'minimum': 0}}},
        ]
    },
    'minProperties': {'type': 'object', 'minProperties': 1},
    'minProperties-optional': {'type': 'object', 'properties': {'a': _LEAF}, 'minProperties': 1},
    'minProperties-declared-name': {
        'type': 'object',
        'properties': {'additionalProperty_1': {'$ref': '#/$defs/Count'}},
        'minProperties': 1,
    },
    'maxProperties': {'type': 'object', 'additionalProperties': True, 'maxProperties': 0},
    'multipleOf-within-exclusive': {'type': 'integer', 'multipleOf': 5, 'exclusiveMinimum': 5, 'exclusiveMaximum': 11},
    'multipleOf-below-maximum': {'type': 'integer', 'multipleOf': 5, 'maximum': 8},
    'multipleOf-fractional-integer': {'type': 'integer', 'multipleOf': 2.5, 'minimum': 0, 'maximum': 10},
    'multipleOf-fractional-integer-off-the-adjacent-multiples': {
        'type': 'integer',
        'multipleOf': 1.5,
        'minimum': 1,
        'maximum': 4,
    },
    'multipleOf-integer-too-large-for-a-float': {'type': 'integer', 'multipleOf': 3, 'minimum': 10**400},
    'multipleOf-fractional-number': {'type': 'number', 'multipleOf': 0.5, 'minimum': 0.3},
    'format-longer-than-maxLength': {'type': 'string', 'format': 'uri', 'maxLength': 3},
    'not': {'type': 'string', 'not': {'const': 'a'}},
    'required-outside-properties': {
        'type': 'object',
        'required': ['x'],
        'additionalProperties': {'type': 'integer'},
    },
    'required-without-additional-properties': {'type': 'object', 'required': ['x']},
    'required-with-empty-additional-properties': {'type': 'object', 'required': ['x'], 'additionalProperties': {}},
    'discriminator-tag-undeclared': {
        'oneOf': [
            {
                'type': 'object',
                'properties': {'v': {'type': 'integer'}},
                'required': ['v'],
                'additionalProperties': {'type': 'integer'},
                'maxProperties': 1,
            }
        ],
        'discriminator': {'propertyName': 'kind'},
    },
    'required-outside-properties-under-oneOf-beside-type': {
        'type': 'object',
        'properties': {'p': {'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}]}},
        'required': ['p'],
        'oneOf': [{'properties': {'p': {'required': ['x']}}}, {'properties': {'p': {'type': 'object'}}}],
    },
}
"""Hand-written schemas Pydantic doesn't generate, for the keywords `TestModel` handles."""

_TEST_MODEL_DEFS: JsonSchema = {
    'Leaf': _LEAF,
    'Flag': True,
    'Alias': {'$ref': '#/$defs/TwoCharacters'},
    'TwoCharacters': {'minLength': 2},
    'Count': {'type': 'integer'},
}
"""Definitions beside `TEST_MODEL_SCHEMAS`."""

UNSUPPORTED_KEYWORDS = {
    'pattern': 'Generating a string that matches a regular expression needs a regex-inverting dependency.',
    'not': 'Only the schema itself drives generation, so a value can match what `not` rejects.',
}
"""Keywords `TestModel` doesn't generate for, so a schema using one can get an argument it rejects."""

PYDANTIC_STRICTER = {
    'decimal': "`Decimal`'s schema accepts any string, so `TestModel` can generate one that isn't a number.",
}
"""Types whose schema accepts an argument their Pydantic validation rejects, which an entry expects."""

_FORMATS = FormatChecker(formats=('date', 'email', 'ipv4', 'ipv6', 'uuid'))
"""The formats `jsonschema` checks with the standard library alone, so the result doesn't depend on what's installed."""


def _arguments_schema(field: JsonSchema, defs: JsonSchema) -> JsonSchema:
    """A tool's arguments schema, with `field` as its one required property."""
    return {'type': 'object', 'properties': {'field': field}, 'required': ['field'], '$defs': defs}


def _test_model_schemas() -> Iterator[tuple[str, JsonSchema, TypeAdapter[object] | None]]:
    for name, field_type in TEST_MODEL_TYPES.items():
        adapter = TypeAdapter[object](field_type)
        field_schema = adapter.json_schema()
        defs = field_schema.pop('$defs', {})
        yield name, _arguments_schema(field_schema, defs), adapter
    for name, field_schema in TEST_MODEL_SCHEMAS.items():
        yield name, _arguments_schema(field_schema, _TEST_MODEL_DEFS), None


def _keywords(schema: Subschema) -> Iterator[str]:
    """Every keyword in `schema` and its subschemas."""
    if isinstance(schema, dict):
        yield from schema
        for subschema in iter_subschemas(schema):
            yield from _keywords(subschema)


class _RecursiveSchemaNode(BaseModel):
    name: str
    children: list[_RecursiveSchemaNode]


class _RecursiveSchemaOptionalNode(BaseModel):
    name: str
    parent: _RecursiveSchemaOptionalNode | None


class _RecursiveSchemaMappingNode(BaseModel):
    name: str
    children: dict[str, _RecursiveSchemaMappingNode]


class _RecursiveSchemaLeaf(BaseModel):
    name: str


class _RecursiveSchemaBranch(BaseModel):
    name: str
    child: _RecursiveSchemaBranch | _RecursiveSchemaLeaf


def test_recursive_schema_tool_args():
    generated_nodes: list[_RecursiveSchemaNode] = []

    def plant(left: _RecursiveSchemaNode, right: _RecursiveSchemaNode) -> str:
        generated_nodes.extend((left, right))
        return f'{len(left.children)}:{len(right.children)}'

    result = Agent(TestModel(), tools=[plant]).run_sync('hello')

    assert result.output == snapshot('{"plant":"0:0"}')
    assert generated_nodes == [
        _RecursiveSchemaNode(name='a', children=[]),
        _RecursiveSchemaNode(name='a', children=[]),
    ]


def test_recursive_schema_structured_output():
    result = Agent(TestModel(), output_type=_RecursiveSchemaOptionalNode).run_sync('hello')

    assert result.output == _RecursiveSchemaOptionalNode(name='a', parent=None)


def test_recursive_schema_additional_properties():
    generated_nodes: list[_RecursiveSchemaMappingNode] = []

    def inspect(node: _RecursiveSchemaMappingNode) -> None:
        generated_nodes.append(node)

    Agent(TestModel(), tools=[inspect]).run_sync('hello')

    assert generated_nodes == [_RecursiveSchemaMappingNode(name='a', children={})]


def test_recursive_schema_union():
    result = Agent(TestModel(), output_type=_RecursiveSchemaBranch).run_sync('hello')

    assert result.output == _RecursiveSchemaBranch(name='a', child=_RecursiveSchemaLeaf(name='a'))


class _RecursiveDiscriminatedLeaf(BaseModel):
    kind: Literal['leaf'] = 'leaf'
    name: str


class _RecursiveDiscriminatedBranch(BaseModel):
    kind: Literal['branch'] = 'branch'
    child: Annotated[_RecursiveDiscriminatedBranch | _RecursiveDiscriminatedLeaf, Field(discriminator='kind')]


class _RecursiveDiscriminatedRoot(BaseModel):
    node: Annotated[_RecursiveDiscriminatedBranch | _RecursiveDiscriminatedLeaf, Field(discriminator='kind')]


def test_recursive_discriminated_union_schema():
    result = Agent(TestModel(), output_type=_RecursiveDiscriminatedRoot).run_sync('hello')

    assert result.output == _RecursiveDiscriminatedRoot(
        node=_RecursiveDiscriminatedBranch(
            child=_RecursiveDiscriminatedLeaf(name='a'),
        )
    )


class _RecursiveRequiredSelf(BaseModel):
    a: _RecursiveRequiredSelf


class _RecursiveAnyOfFallback(BaseModel):
    x: _RecursiveRequiredSelf | str


def test_recursive_schema_any_of_fallback_when_required_key_is_unproductive():
    result = Agent(TestModel(), output_type=_RecursiveAnyOfFallback).run_sync('hello')

    assert result.output == _RecursiveAnyOfFallback(x='a')


def test_recursive_schema_generation_step_budget(monkeypatch: pytest.MonkeyPatch):
    """Drive the private generator directly: this hand-written `$defs` cycle has no typed-model equivalent, no
    request is involved, and an agent run would only wrap the same call in retries."""
    monkeypatch.setattr('pydantic_ai.models.test._MAX_GENERATION_STEPS', 5)
    defs = {f'D{i}': {'anyOf': [{'$ref': f'#/$defs/D{(i + 1) % 6}'} for _ in range(3)]} for i in range(6)}
    with pytest.raises(UserError, match='within 5 steps'):
        _JsonSchemaTestData({'$defs': defs, '$ref': '#/$defs/D0'}).generate()


def test_recursive_schema_generation_stops_at_unproductive_branches():
    """Drive the private generator directly: these hand-written schemas pin raw generator results (sentinel
    propagation as `UserError`, valid empty containers) that no request is involved in producing."""
    recursive_any_of: JsonSchema = {
        '$defs': {'Node': {'anyOf': [{'$ref': '#/$defs/Node'}]}},
        '$ref': '#/$defs/Node',
    }
    with pytest.raises(UserError, match='no finite instance'):
        _JsonSchemaTestData(recursive_any_of).generate()

    recursive_min_properties: JsonSchema = {
        '$defs': {
            'Node': {
                'type': 'object',
                'minProperties': 1,
                'additionalProperties': {'$ref': '#/$defs/Node'},
            }
        },
        '$ref': '#/$defs/Node',
    }
    with pytest.raises(UserError, match='no finite instance'):
        _JsonSchemaTestData(recursive_min_properties).generate()

    recursive_prefix_items: JsonSchema = {
        '$defs': {'Node': {'type': 'array', 'prefixItems': [{'$ref': '#/$defs/Node'}]}},
        '$ref': '#/$defs/Node',
    }
    assert _JsonSchemaTestData(recursive_prefix_items).generate() == []

    recursive_prefix_min_items: JsonSchema = {
        '$defs': {'Node': {'type': 'array', 'prefixItems': [{'$ref': '#/$defs/Node'}], 'minItems': 1}},
        '$ref': '#/$defs/Node',
    }
    with pytest.raises(UserError, match='no finite instance'):
        _JsonSchemaTestData(recursive_prefix_min_items).generate()

    recursive_min_items: JsonSchema = {
        '$defs': {'Node': {'type': 'array', 'minItems': 1, 'items': {'$ref': '#/$defs/Node'}}},
        '$ref': '#/$defs/Node',
    }
    with pytest.raises(UserError, match='no finite instance'):
        _JsonSchemaTestData(recursive_min_items).generate()

    # An unproductive prefix slot ends the array there; the `items` value must not spill into it.
    prefix_then_items: JsonSchema = {
        '$defs': {
            'N': {
                'type': 'object',
                'required': ['a'],
                'properties': {'a': {'$ref': '#/$defs/N'}},
            }
        },
        'type': 'array',
        'prefixItems': [{'$ref': '#/$defs/N'}],
        'items': {'type': 'integer'},
    }
    assert _JsonSchemaTestData(prefix_then_items).generate() == []

    # Every `oneOf` member is unproductive, so generation ends with no finite instance.
    recursive_one_of: JsonSchema = {
        '$defs': {
            'Node': {
                'type': 'object',
                'required': ['a'],
                'properties': {'a': {'$ref': '#/$defs/Node'}},
            }
        },
        'oneOf': [{'$ref': '#/$defs/Node'}],
    }
    with pytest.raises(UserError, match='no finite instance'):
        _JsonSchemaTestData(recursive_one_of).generate()

    # The `propertyNames` filler is recursive too, so `minProperties` cannot be reached through it either.
    recursive_property_names: JsonSchema = {
        '$defs': {
            'Node': {
                'type': 'object',
                'propertyNames': {'enum': ['a', 'b']},
                'additionalProperties': {'$ref': '#/$defs/Node'},
                'minProperties': 1,
            }
        },
        '$ref': '#/$defs/Node',
    }
    with pytest.raises(UserError, match='no finite instance'):
        _JsonSchemaTestData(recursive_property_names).generate()


def test_percent_encoded_ref_cycle_falls_back_to_as_written_reading():
    """Drive the private generator directly: the percent-encoded `$defs` name is a hand-written schema shape with
    no typed-model equivalent, and no request is involved in pinning the fallback reading.

    The decoded reading resolves `#/$defs/y%20z` to the cyclic `y z` definition, so generation stops at the
    recursive sentinel; the as-written retry then finds no `y%20z` member and its `KeyError` is final, as on
    `main`. Without the retry the sentinel would surface as a `UserError` instead.
    """
    schema: JsonSchema = {
        '$defs': {'y z': {'$ref': '#/$defs/y%20z'}},
        '$ref': '#/$defs/y%20z',
    }
    with pytest.raises(KeyError, match=r'y%20z'):
        _JsonSchemaTestData(schema).generate()


@pytest.mark.parametrize(
    'items',
    [
        pytest.param({'type': 'integer'}, id='plain'),
        pytest.param({'anyOf': [{'type': 'integer'}, {'type': 'string'}]}, id='anyOf'),
    ],
)
def test_generation_step_budget_does_not_cap_finite_schemas(monkeypatch: pytest.MonkeyPatch, items: JsonSchema):
    """Drive the private generator directly: pinning the budget against first-choice evaluations needs a patched
    limit and a shrunk input, which no agent run can express; no request is involved."""
    monkeypatch.setattr('pydantic_ai.models.test._MAX_GENERATION_STEPS', 5)
    schema: JsonSchema = {'type': 'array', 'items': items, 'minItems': 6}
    generated = _JsonSchemaTestData(schema).generate()

    assert len(generated) == 6


@pytest.mark.parametrize(
    ('output_type', 'expected'),
    [
        pytest.param(dict[_Color, int], {_Color.RED: 0}, id='enum'),
        pytest.param(dict[Literal['r', 'b'], int], {'r': 0}, id='literal'),
        pytest.param(dict[UUID, int], {UUID(int=0): 0}, id='uuid'),
    ],
)
def test_testmodel_output_dict_propertynames_valid(output_type: TypeForm[object], expected: object):
    result = Agent(TestModel(), output_type=output_type).run_sync('hello')
    assert result.output == expected


def test_testmodel_output_dict_literal_minlen_propertynames_valid():
    result = Agent(TestModel(), output_type=Annotated[dict[Literal['r', 'b'], int], MinLen(2)]).run_sync('hello')
    assert result.output == {'r': 0, 'b': 0}


def test_testmodel_tool_argument_dict_enum_propertynames_valid():
    calls: list[dict[_Color, int]] = []

    def paint(counts: dict[_Color, int]) -> None:
        calls.append(counts)

    Agent(TestModel(), tools=[paint]).run_sync('hello')
    assert calls == [{_Color.RED: 0}]


@pytest.mark.parametrize(
    ('name', 'schema', 'adapter'), [pytest.param(*case, id=case[0]) for case in _test_model_schemas()]
)
def test_test_model_arguments_validate(name: str, schema: JsonSchema, adapter: TypeAdapter[object] | None):
    """`TestModel`'s arguments for each seed validate against their schema, and against the Pydantic type behind it.

    A schema using an `UNSUPPORTED_KEYWORDS` keyword, or a `PYDANTIC_STRICTER` type, is expected to get an invalid
    argument for some seed, so the entry has to go once `TestModel` generates valid ones.
    """
    invalid: dict[int, list[str]] = {}
    for seed in range(3):
        arguments = _JsonSchemaTestData(schema, seed).generate()
        errors = [
            error.message for error in validator_for(schema)(schema, format_checker=_FORMATS).iter_errors(arguments)
        ]
        if adapter is not None:
            try:
                # Tool arguments arrive as JSON, so they're validated in JSON mode.
                adapter.validate_json(json.dumps(arguments['field']))
            except ValidationError as e:
                errors.extend(error['msg'] for error in e.errors())
        if errors:
            invalid[seed] = errors
    if expected := sorted(UNSUPPORTED_KEYWORDS.keys() & set(_keywords(schema))) or PYDANTIC_STRICTER.get(name):
        assert invalid, f'`TestModel` now generates valid arguments for `{name}`: remove the entry for {expected}'
    else:
        assert not invalid, f'`TestModel` generates invalid arguments for `{name}`: {invalid}'


def test_structured_dict_required_key_outside_properties():
    """`StructuredDict` validates the required key `TestModel` generates from `additionalProperties`.

    Not a VCR test: `TestModel` talks to no provider.
    """
    schema: JsonSchema = {'type': 'object', 'required': ['x'], 'additionalProperties': {'type': 'integer'}}
    agent = Agent(TestModel(), output_type=StructuredDict(schema, validate=True))
    result = agent.run_sync('go')
    assert result.output == {'x': 0}


def test_test_model_schema_only_tool_required_key_outside_properties():
    """A schema-only tool gets the required key `properties` doesn't declare, so its function receives it.

    Not a VCR test: `TestModel` talks to no provider.
    """
    schema: JsonSchema = {'type': 'object', 'required': ['x'], 'additionalProperties': {'type': 'integer'}}
    calls: list[int] = []

    def f(x: int) -> str:
        calls.append(x)
        return 'done'

    tool = Tool.from_schema(f, name='f', description='f', json_schema=schema)
    Agent(TestModel(), tools=[tool]).run_sync('go')
    assert calls == [0]


@pytest.mark.parametrize(
    ('schema', 'expected'),
    [
        pytest.param(
            {
                'type': 'object',
                'properties': {'id': {'type': 'integer'}},
                'anyOf': [{'type': 'object', 'required': ['id']}, {'type': 'object'}],
            },
            {},
            id='declared-beside-any-of',
        ),
        pytest.param(
            {
                'type': 'object',
                'anyOf': [
                    {'type': 'object', 'required': ['x', 'a'], 'propertyNames': {'const': 'x'}},
                    {'type': 'object', 'maxProperties': 0},
                ],
            },
            {},
            id='member-forbids-its-own-required-key',
        ),
        pytest.param(
            {
                'type': 'object',
                'unevaluatedProperties': False,
                'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}],
            },
            {},
            id='unevaluated-properties-beside-any-of',
        ),
        pytest.param(
            {
                '$defs': {'U': {'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}]}},
                '$ref': '#/$defs/U',
                'properties': {'x': {'type': 'integer'}},
            },
            {},
            id='declared-beside-ref-to-any-of',
        ),
        pytest.param(
            {
                'type': 'object',
                'unevaluatedProperties': False,
                'allOf': [{'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}]}],
            },
            {},
            id='all-of-around-any-of',
        ),
        pytest.param(
            {
                '$defs': {'U': {'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}]}},
                'type': 'object',
                'unevaluatedProperties': False,
                'allOf': [{'$ref': '#/$defs/U'}],
            },
            {},
            id='all-of-around-ref-to-any-of',
        ),
        pytest.param(
            {
                'type': 'object',
                'allOf': [
                    {
                        'anyOf': [
                            {'type': 'object', 'required': ['x', 'a'], 'propertyNames': {'const': 'x'}},
                            {'type': 'object', 'maxProperties': 0},
                        ]
                    }
                ],
            },
            {},
            id='all-of-around-member-forbidding-its-required-key',
        ),
        pytest.param(
            {
                'type': 'object',
                'unevaluatedProperties': False,
                'allOf': [{'oneOf': [{'type': 'object', 'required': ['x']}, {'type': 'object', 'maxProperties': 0}]}],
            },
            {},
            id='all-of-around-one-of',
        ),
        pytest.param(
            {'oneOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}]},
            {},
            id='overlapping-one-of',
        ),
        pytest.param(
            _arguments_schema(
                {
                    'oneOf': [
                        {'type': 'object', 'required': ['x'], 'additionalProperties': {'type': 'integer'}},
                        {'type': 'object'},
                    ]
                },
                {},
            ),
            {'field': {'additionalProperty': 0}},
            id='nested-one-of',
        ),
        pytest.param(
            {'allOf': [{'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'object'}]}]},
            {},
            id='all-of-only-around-any-of',
        ),
        pytest.param(
            {
                'anyOf': [
                    {
                        'type': 'object',
                        'properties': {'p': {'type': 'object', 'required': ['x']}},
                        'required': ['p'],
                    },
                    {'type': 'object'},
                ]
            },
            {'p': {}},
            id='nested-object-under-any-of',
        ),
    ],
)
def test_test_model_multi_member_union_leaves_out_undeclared_required_key(
    schema: JsonSchema, expected: dict[str, object]
):
    """Behind a union with another member that could be an object or array, an undeclared required key stays absent.

    That holds for objects nested in the picked member too.

    Not a VCR test: `TestModel` talks to no provider.
    """
    assert _JsonSchemaTestData(schema).generate() == expected
    for seed in range(3):
        validator_for(schema)(schema).validate(_JsonSchemaTestData(schema, seed).generate())


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param({'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'null'}]}, id='any-of-null'),
        pytest.param(
            {
                '$defs': {'Model': {'type': 'object', 'required': ['x']}},
                'anyOf': [{'$ref': '#/$defs/Model'}, {'type': 'null'}],
            },
            id='optional-model',
        ),
        pytest.param({'oneOf': [{'type': 'object', 'required': ['x']}, {'type': 'null'}]}, id='one-of-null'),
        pytest.param({'anyOf': [{'type': 'object', 'required': ['x']}, False]}, id='false'),
        pytest.param({'anyOf': [{'type': 'object', 'required': ['x']}, {'const': 1}]}, id='scalar-const'),
        pytest.param({'anyOf': [{'type': 'object', 'required': ['x']}, {'enum': ['b']}]}, id='scalar-enum'),
        pytest.param(
            {'anyOf': [{'type': 'object', 'required': ['x']}, {'type': ['string', 'null']}]}, id='scalar-type-list'
        ),
        pytest.param(
            {'allOf': [{'anyOf': [{'type': 'object', 'required': ['x']}, {'type': 'null'}]}]}, id='all-of-nullable'
        ),
    ],
)
def test_test_model_scalar_rivals_keep_undeclared_required_key(schema: JsonSchema):
    """Beside members that can't be an object or array, an object member's undeclared required key is generated.

    Not a VCR test: `TestModel` talks to no provider.
    """
    assert _JsonSchemaTestData(schema).generate() == {'x': 'a'}


@pytest.mark.parametrize(
    'rival',
    [
        pytest.param(True, id='true'),
        pytest.param({}, id='empty'),
        pytest.param({'const': {}}, id='object-const'),
        pytest.param({'enum': [['a']]}, id='array-enum'),
        pytest.param({'type': ['null', 'array']}, id='array-in-type-list'),
    ],
)
def test_test_model_container_rival_leaves_out_undeclared_required_key(rival: JsonSchema | bool):
    """Beside a member that could be an object or array, an undeclared required key stays absent.

    Not a VCR test: `TestModel` talks to no provider.
    """
    schema: JsonSchema = {'anyOf': [{'type': 'object', 'required': ['x']}, rival]}
    assert _JsonSchemaTestData(schema).generate() == {}


_EMPTY_OBJECT: dict[str, object] = {}


@pytest.mark.parametrize(
    ('schema', 'expected'),
    [
        pytest.param(
            {
                'type': 'object',
                'properties': {'additionalProperty': {'type': 'object', 'maxProperties': 0}},
                'additionalProperties': {'type': 'object', 'required': ['x']},
            },
            [{'additionalProperty': _EMPTY_OBJECT}] * 3,
            id='declared-additional-property-name',
        ),
        pytest.param(
            {
                'type': 'object',
                'required': ['additionalProperty_1'],
                'minProperties': 2,
                'additionalProperties': {'type': 'integer'},
                'dependentRequired': {'additionalProperty_1': ['additionalProperty']},
            },
            [{'additionalProperty': seed, 'additionalProperty_1': seed} for seed in range(3)],
            id='min-properties-with-dependent-required',
        ),
        pytest.param(
            {
                '$defs': {'Value': {'$anchor': 'value', 'type': 'integer'}},
                'type': 'object',
                'required': ['x'],
                'maxProperties': 0,
                'additionalProperties': {'$ref': '#value'},
            },
            [_EMPTY_OBJECT] * 3,
            id='max-properties-with-anchor-ref',
        ),
        pytest.param(
            {'type': 'object', 'required': ['x'], 'additionalProperties': False},
            [_EMPTY_OBJECT] * 3,
            id='additional-properties-false',
        ),
    ],
)
def test_test_model_other_keywords_leave_out_undeclared_required_key(
    schema: JsonSchema, expected: list[dict[str, object]]
):
    """Another keyword, `additionalProperties: false`, or a declared synthetic name keeps undeclared keys out.

    Not a VCR test: `TestModel` talks to no provider.
    """
    assert [_JsonSchemaTestData(schema, seed).generate() for seed in range(3)] == expected


def test_test_model_undeclared_discriminator_tag_is_left_out():
    """A discriminator tag that only the generator requires, and `properties` doesn't declare, stays absent.

    Not a VCR test: `TestModel` talks to no provider.
    """
    schema: JsonSchema = {
        'oneOf': [{'type': 'object', 'properties': {'v': {'type': 'integer'}}, 'required': ['v']}],
        'discriminator': {'propertyName': 'kind'},
    }
    assert _JsonSchemaTestData(schema).generate() == {'v': 0}


def test_test_model_pattern_properties_leave_out_undeclared_required_key():
    """With `patternProperties`, an undeclared required key stays absent, also in the additional values.

    Not a VCR test: `TestModel` talks to no provider.
    """
    schema: JsonSchema = {
        'type': 'object',
        'required': ['x'],
        'patternProperties': {'^add': {'maxProperties': 0}},
        'additionalProperties': {'type': 'object', 'required': ['y']},
    }
    assert _JsonSchemaTestData(schema).generate() == {'additionalProperty': {}}


_NESTED_NODE: JsonSchema = {'type': 'object', 'required': ['c'], 'additionalProperties': {'$ref': '#/$defs/N'}}
_ANY_OBJECT: JsonSchema = {'type': 'object'}
_NEEDS_X: JsonSchema = {'type': 'object', 'required': ['x']}
_X_UNION: JsonSchema = {'anyOf': [_NEEDS_X, _ANY_OBJECT]}


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param(
            {'$defs': {'N': _NESTED_NODE}, 'anyOf': [{'$ref': '#/$defs/N'}, _ANY_OBJECT]}, id='recursive-any-of'
        ),
        pytest.param(
            {
                '$defs': {
                    'N': {
                        'type': 'object',
                        'required': ['c'],
                        'additionalProperties': {'anyOf': [{'$ref': '#/$defs/N'}, {'type': 'null'}]},
                    }
                },
                '$ref': '#/$defs/N',
            },
            id='nullable-recursion',
        ),
        pytest.param({'type': 'object', 'dependentSchemas': {'x': False}, **_X_UNION}, id='dependent-schemas'),
        pytest.param({'type': 'object', 'dependentRequired': {'x': ['z']}, **_X_UNION}, id='dependent-required'),
        pytest.param({'type': 'object', 'if': {'required': ['x']}, 'then': False, **_X_UNION}, id='if-then'),
        pytest.param(
            {
                '$defs': {'R': _X_UNION},
                'type': 'object',
                'unevaluatedProperties': False,
                'allOf': [{'$ref': '#/$defs/R'}, {'$ref': '#/$defs/R', 'anyOf': [_ANY_OBJECT]}],
            },
            id='ref-with-sibling-any-of',
        ),
        pytest.param(
            {
                'oneOf': [
                    {'allOf': [{'type': 'object', 'properties': {'kind': {'const': 'a'}}}, {'required': ['kind']}]},
                    {'allOf': [{'type': 'object', 'properties': {'kind': {'const': 'b'}}}, {'required': ['kind']}]},
                ],
                'discriminator': {'propertyName': 'kind'},
            },
            id='discriminated-all-of',
        ),
        pytest.param(
            {'type': 'object', 'properties': {'p': {'anyOf': [_NEEDS_X, {'type': 'null'}]}}, 'required': ['p']},
            id='nullable-property',
        ),
        pytest.param(
            {
                'type': 'object',
                'patternProperties': {'^add': {'maxProperties': 0}},
                'additionalProperties': _NEEDS_X,
            },
            id='pattern-properties',
        ),
    ],
)
def test_test_model_required_keys_keep_arguments_valid(schema: JsonSchema):
    """Where `required` binds only some instances, generating for it must not make the arguments invalid.

    Not a VCR test: `TestModel` talks to no provider.
    """
    for seed in range(3):
        validator_for(schema)(schema).validate(_JsonSchemaTestData(schema, seed).generate())


@pytest.mark.parametrize('node_type', ['object', ['object', 'null']])
def test_test_model_recursive_undeclared_required_key_is_left_out(node_type: str | list[str]):
    """A required key whose `additionalProperties` value recurses stays absent rather than failing the run.

    Not a VCR test: `TestModel` talks to no provider.
    """
    node: JsonSchema = {'type': node_type, 'required': ['child'], 'additionalProperties': {'$ref': '#/$defs/Node'}}
    schema = _arguments_schema({'$ref': '#/$defs/Node'}, {'Node': node})
    assert _JsonSchemaTestData(schema).generate() == {'field': {}}


def test_test_model_required_keys_keep_schema_order():
    """Declared keys follow `properties`, then undeclared ones follow `required`, whatever the hash seed.

    Not a VCR test: `TestModel` talks to no provider.
    """
    undeclared = ['h', 'c', 'f', 'a', 'g', 'b', 'e', 'd']
    schema: JsonSchema = {
        'type': 'object',
        'properties': {'z': {'type': 'integer'}, 'y': {'type': 'integer'}},
        'required': [*undeclared, 'y', 'z'],
    }
    assert list(_JsonSchemaTestData(schema).generate()) == ['z', 'y', *undeclared]


@pytest.mark.parametrize(
    'schema',
    [
        pytest.param(_arguments_schema({'allOf': [{'$ref': '#/$defs/Missing'}]}, {}), id='allOf-missing-ref'),
        pytest.param(
            _arguments_schema({'$ref': '#/$defs/Loop'}, {'Loop': {'allOf': [{'$ref': '#/$defs/Loop'}]}}),
            id='allOf-cycle',
        ),
        pytest.param(
            _arguments_schema({'type': 'number', 'multipleOf': 3e-308, 'minimum': 1e10}, {}), id='multipleOf-overflows'
        ),
        pytest.param(_arguments_schema({'type': 'string', 'allOf': True}, {}), id='allOf-not-a-list'),
        pytest.param(
            _arguments_schema({'type': 'string', 'allOf': [{'allOf': None}]}, {}), id='nested-allOf-not-a-list'
        ),
        pytest.param(_arguments_schema({'type': 'string', 'allOf': [{'$ref': 5}]}, {}), id='allOf-ref-not-a-string'),
        pytest.param(
            {**_arguments_schema({'type': 'string', 'allOf': [{'$ref': '#/$defs/Leaf'}]}, {}), '$defs': []},
            id='defs-not-an-object',
        ),
        pytest.param(
            _arguments_schema({'type': 'string', 'allOf': [{'properties': 5, 'required': 5}]}, {}),
            id='allOf-member-properties-not-an-object',
        ),
        pytest.param(_arguments_schema({'type': 'string', 'format': ['email']}, {}), id='format-not-a-string'),
        pytest.param(
            _arguments_schema({'type': 'string', 'format': 'email', 'maxLength': '3'}, {}),
            id='format-length-not-a-number',
        ),
        pytest.param(_arguments_schema({'type': 'object', 'minProperties': '1'}, {}), id='minProperties-not-a-number'),
        pytest.param(
            _arguments_schema({'type': 'object', 'additionalProperties': True, 'maxProperties': '0'}, {}),
            id='maxProperties-not-a-number',
        ),
        pytest.param(
            _arguments_schema({'type': 'integer', 'multipleOf': 2.5, 'minimum': 10**400}, {}),
            id='multipleOf-fractional-step-for-an-integer-too-large-for-a-float',
        ),
        pytest.param(
            _arguments_schema({'type': 'integer', 'multipleOf': float('inf'), 'minimum': 1}, {}),
            id='multipleOf-infinite',
        ),
        pytest.param(
            _arguments_schema(
                {'$ref': '#/$defs/Filter'},
                {
                    'Filter': {
                        'type': 'object',
                        'properties': {
                            'and': {'type': 'array', 'items': {'$ref': '#/$defs/Filter'}},
                            'eq': {'type': 'string'},
                        },
                        'minProperties': 1,
                    }
                },
            ),
            id='minProperties-recursive',
        ),
    ],
)
def test_test_model_generates_for_schemas_it_cant_satisfy(schema: JsonSchema):
    """`TestModel` still generates arguments where `allOf`, `multipleOf`, `format` or an object size bound can't be
    honored, as it did when it ignored them, rather than raising."""
    assert 'field' in _JsonSchemaTestData(schema).generate()


@pytest.mark.parametrize(
    ('fmt', 'seed', 'expected'),
    [
        pytest.param('uuid', -1, 'ffffffff-ffff-ffff-ffff-ffffffffffff', id='uuid-negative'),
        pytest.param('duration', -1, 'PT1S', id='duration-negative'),
        pytest.param('date', 10**7, '9405-01-28', id='date-past-9999'),
        pytest.param('date-time', -(10**7), '4641-12-04T00:00:00Z', id='date-time-before-year-1'),
    ],
)
def test_test_model_generates_a_format_for_any_seed(fmt: str, seed: int, expected: str):
    """A seed outside what a format holds, like a negative UUID or a date past 9999, still gets a value of it.

    `jsonschema` checks neither `duration` nor `date-time` without extra packages, so the values are pinned here.
    """
    schema = _arguments_schema({'type': 'string', 'format': fmt}, {})
    assert _JsonSchemaTestData(schema, seed=seed).generate() == {'field': expected}
