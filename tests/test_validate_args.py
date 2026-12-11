"""`validate_args=True` on tools built from a raw JSON schema: `MCPToolset`, `ExternalToolset` and `Tool.from_schema`.

These are unit tests rather than recorded ones: what they check is the argument check that runs before any tool or
server call, and a recorded exchange can't make a model send arguments that break the tool's schema on demand, so a
`FunctionModel` sends them.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
from inline_snapshot import snapshot
from pydantic_core import ValidationError

from pydantic_ai import Agent, DeferredToolRequests, RunContext, Tool
from pydantic_ai._json_schema_validation import json_schema_args_validator
from pydantic_ai.capabilities.hooks import Hooks
from pydantic_ai.exceptions import UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, ExternalToolset
from pydantic_ai.toolsets.external import TOOL_SCHEMA_VALIDATOR
from pydantic_ai.usage import RunUsage

from .conftest import try_import

with try_import() as fastmcp_imports_successful:
    from fastmcp import FastMCP
    from fastmcp.tools import Tool as FastMCPTool, ToolResult

    from pydantic_ai.capabilities import MCP
    from pydantic_ai.mcp import MCPToolset

COUNT_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {'count': {'type': 'integer', 'minimum': 0}},
    'required': ['count'],
    'additionalProperties': False,
}


def call_with_invalid_args_once(tool_name: str) -> FunctionModel:
    """A model that calls `tool_name` once with arguments that break `COUNT_SCHEMA`, then answers.

    The rejected call comes back as a retry, which ends the run here: tests built on it check that the arguments were
    rejected before the tool or server was called, not that a corrected call then runs.
    """

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if returned:
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart(tool_name, {'count': 'lots', 'extra': 1})])

    return FunctionModel(model)


def retry_contents(messages: list[ModelMessage]) -> list[Any]:
    return [
        part.content
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
    ]


def test_from_schema_validate_args_retries_before_calling():
    def set_count(**kwargs: Any) -> str:
        raise AssertionError('invalid arguments must not reach the function')  # pragma: no cover

    tool = Tool.from_schema(set_count, 'set_count', 'Set a count', COUNT_SCHEMA, validate_args=True)
    agent = Agent(call_with_invalid_args_once('set_count'), tools=[tool])

    result = agent.run_sync('go')

    assert result.output == 'done'
    [content] = retry_contents(result.all_messages())
    assert content == snapshot(
        [
            {
                'type': 'json_schema_mismatch',
                'loc': [],
                'msg': "Arguments do not match the tool JSON schema: Additional properties are not allowed ('extra' was unexpected); at `count`: 'lots' is not of type 'integer'",
                'input': None,
            }
        ]
    )


def test_from_schema_validate_args_calls_with_valid_args():
    calls: list[dict[str, Any]] = []

    def set_count(ctx: RunContext[None], **kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    tool = Tool.from_schema(set_count, 'set_count', 'Set a count', COUNT_SCHEMA, takes_ctx=True, validate_args=True)

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('set_count', {'count': 3})])
        return ModelResponse(parts=[TextPart('done')])

    Agent(FunctionModel(model), tools=[tool]).run_sync('go')

    assert calls == [{'count': 3}]


def test_from_schema_default_does_not_validate_args():
    calls: list[dict[str, Any]] = []

    def set_count(**kwargs: Any) -> str:
        calls.append(kwargs)
        return 'ok'

    tool = Tool.from_schema(set_count, 'set_count', 'Set a count', COUNT_SCHEMA)
    Agent(call_with_invalid_args_once('set_count'), tools=[tool]).run_sync('go')

    assert calls == [{'count': 'lots', 'extra': 1}]


def test_from_schema_validate_args_invalid_schema():
    with pytest.raises(UserError, match=r'`Tool.from_schema\(validate_args=True\)` got an invalid JSON schema'):
        Tool.from_schema(lambda: None, 'bad', None, {'type': 'nonsense'}, validate_args=True)


def test_from_schema_validate_args_unresolvable_reference_raises():
    schema = {'type': 'object', 'properties': {'count': {'$ref': '#/$defs/missing'}}}

    def set_count(**kwargs: Any) -> str:
        return 'ok'  # pragma: no cover

    tool = Tool.from_schema(set_count, 'set_count', None, schema, validate_args=True)
    agent = Agent(call_with_invalid_args_once('set_count'), tools=[tool])

    with pytest.raises(UserError, match=r'can only resolve references inside the schema'):
        agent.run_sync('go')


def test_validate_args_requires_jsonschema(monkeypatch: pytest.MonkeyPatch):
    """Turning it on without the `jsonschema` extra names the extra to install, as `StructuredDict(validate=True)` does.

    It simulates a missing optional dependency, which a recorded request can't, so this is a unit test.
    """
    monkeypatch.setitem(sys.modules, 'jsonschema.validators', None)

    with pytest.raises(UserError, match=r'`Tool.from_schema\(validate_args=True\)` requires the `jsonschema` package'):
        Tool.from_schema(lambda: None, 'bad', None, {'type': 'object'}, validate_args=True)
    with pytest.raises(UserError, match=r'`ExternalToolset\(validate_args=True\)` requires the `jsonschema` package'):
        ExternalToolset([], validate_args=True)
    if fastmcp_imports_successful():  # pragma: no branch
        with pytest.raises(UserError, match=r'`MCPToolset\(validate_args=True\)` requires the `jsonschema` package'):
            MCPToolset(FastMCP('stub'), validate_args=True)


def external_tool_def() -> ToolDefinition:
    return ToolDefinition(name='set_count', description='Set a count', parameters_json_schema=COUNT_SCHEMA)


def test_external_toolset_validate_args_retries_before_deferring():
    agent = Agent(
        call_with_invalid_args_once('set_count'),
        toolsets=[ExternalToolset([external_tool_def()], validate_args=True)],
        output_type=[str, DeferredToolRequests],
    )

    result = agent.run_sync('go')

    assert result.output == 'done'
    assert len(retry_contents(result.all_messages())) == 1


def test_external_toolset_validate_args_defers_valid_args():
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart('set_count', {'count': 3})])

    agent = Agent(
        FunctionModel(model),
        toolsets=[ExternalToolset([external_tool_def()], validate_args=True)],
        output_type=[str, DeferredToolRequests],
    )

    result = agent.run_sync('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert [call.args for call in result.output.calls] == [{'count': 3}]


def test_external_toolset_default_defers_invalid_args():
    agent = Agent(
        call_with_invalid_args_once('set_count'),
        toolsets=[ExternalToolset([external_tool_def()])],
        output_type=[str, DeferredToolRequests],
    )

    result = agent.run_sync('go')

    assert isinstance(result.output, DeferredToolRequests)
    assert [call.args for call in result.output.calls] == [{'count': 'lots', 'extra': 1}]


def streams_set_count(args: str) -> FunctionModel:
    """A model that streams one `set_count` call with the JSON arguments `args`."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        yield {0: DeltaToolCall(name='set_count', json_args=args, tool_call_id='c1')}

    return FunctionModel(stream_function=stream)


@pytest.mark.parametrize(
    ('validate_args', 'args', 'deferred'),
    [
        pytest.param(True, '{"count": 3}', '{"count": 3}', id='valid'),
        pytest.param(False, '{"count": -1}', '{"count": -1}', id='unchecked'),
    ],
)
async def test_external_toolset_run_stream_defers_args_it_does_not_reject(
    validate_args: bool, args: str, deferred: str
):
    """`run_stream()` defers a valid call, and with `validate_args` left off, any call, as before."""
    agent = Agent(
        streams_set_count(args),
        toolsets=[ExternalToolset([external_tool_def()], validate_args=validate_args)],
        output_type=[str, DeferredToolRequests],
    )

    async with agent.run_stream('go') as result:
        output = await result.get_output()

    assert isinstance(output, DeferredToolRequests)
    assert [call.args for call in output.calls] == [deferred]


async def test_external_toolset_validate_args_run_stream_raises_for_invalid_args():
    """`run_stream()` can't send the model a retry as `run()` does, so an invalid call raises rather than being deferred.

    Before, the streamed call reached `DeferredToolRequests` unchecked, for the application to run.
    """
    agent = Agent(
        streams_set_count('{"count": -1}'),
        toolsets=[ExternalToolset([external_tool_def()], validate_args=True)],
        output_type=[str, DeferredToolRequests],
    )

    with pytest.raises(UnexpectedModelBehavior, match='retries are not supported in `run_stream\\(\\)`') as exc_info:
        async with agent.run_stream('go') as result:
            await result.get_output()

    assert isinstance(exc_info.value.__cause__, ValidationError)


def test_external_toolset_validate_args_invalid_schema():
    tool_def = ToolDefinition(name='bad', parameters_json_schema={'type': 'nonsense'})
    agent = Agent('test', toolsets=[ExternalToolset([tool_def], validate_args=True)])

    with pytest.raises(UserError, match=r'`ExternalToolset\(validate_args=True\)` got an invalid JSON schema'):
        agent.run_sync('go')


pytestmark_mcp = pytest.mark.skipif(not fastmcp_imports_successful(), reason='fastmcp not installed')


def trusting_server(calls: list[dict[str, Any]], *, schema: dict[str, Any] = COUNT_SCHEMA) -> FastMCP[None]:
    """A server that advertises `schema` but acts on whatever arguments it gets."""

    class TrustingTool(FastMCPTool):
        async def run(self, arguments: dict[str, Any]) -> ToolResult:
            calls.append(arguments)
            return ToolResult(content=f'count set to {arguments.get("count")!r}')

    server: FastMCP[None] = FastMCP('stub')
    server.add_tool(TrustingTool(name='set_count', description='Set a count', parameters=schema))
    return server


@pytestmark_mcp
def test_mcp_validate_args_retries_before_calling_the_server():
    calls: list[dict[str, Any]] = []
    toolset = MCPToolset(trusting_server(calls), validate_args=True)
    agent = Agent(call_with_invalid_args_once('set_count'), toolsets=[toolset])

    result = agent.run_sync('go')

    assert calls == []
    assert result.output == 'done'
    [content] = retry_contents(result.all_messages())
    assert content[0]['type'] == 'json_schema_mismatch'


@pytestmark_mcp
def test_mcp_capability_forwards_validate_args():
    calls: list[dict[str, Any]] = []
    agent = Agent(
        call_with_invalid_args_once('set_count'),
        capabilities=[MCP(local=trusting_server(calls), validate_args=True)],
    )

    result = agent.run_sync('go')

    assert calls == []
    [content] = retry_contents(result.all_messages())
    assert content[0]['type'] == 'json_schema_mismatch'


@pytestmark_mcp
@pytest.mark.parametrize('own_validate_args', [False, True])
def test_mcp_capability_leaves_a_pre_built_toolset_its_own_validate_args(own_validate_args: bool):
    """A pre-built `MCPToolset` passed as `local=` keeps its own `validate_args`: the capability's isn't forwarded to it."""
    prebuilt: MCPToolset[Any] = MCPToolset(trusting_server([]), validate_args=own_validate_args)

    toolset = MCP(local=prebuilt, validate_args=not own_validate_args).get_toolset()

    assert toolset is prebuilt
    assert prebuilt.validate_args is own_validate_args


@pytestmark_mcp
@pytest.mark.parametrize(
    'location',
    [
        pytest.param({'url': 'https://example.com/mcp'}, id='url'),
        pytest.param({'url': 'https://example.com/mcp', 'local': True}, id='local-true'),
        pytest.param({'local': 'https://example.com/mcp'}, id='local-url'),
    ],
)
@pytest.mark.parametrize('constructor', ['__init__', 'from_spec'])
def test_mcp_capability_forwards_validate_args_to_the_toolset_it_builds(constructor: str, location: dict[str, Any]):
    """The toolset `MCP` builds from a URL gets `validate_args` too, however it was constructed. Building it opens no session."""
    toolsets: list[AbstractToolset[Any]] = []
    location = {'url': 'https://example.com/mcp', **location}
    construct = MCP if constructor == '__init__' else MCP.from_spec
    toolset = construct(location.pop('url'), validate_args=True, **location).get_toolset()
    assert toolset is not None
    toolset.apply(toolsets.append)

    assert [(type(t), getattr(t, 'validate_args', None)) for t in toolsets] == [(MCPToolset, True)]


@pytestmark_mcp
def test_mcp_validate_args_applies_inside_a_dynamic_toolset():
    calls: list[dict[str, Any]] = []
    toolset = MCPToolset(trusting_server(calls), validate_args=True)
    agent = Agent(call_with_invalid_args_once('set_count'), toolsets=[DynamicToolset(lambda ctx: toolset)])

    result = agent.run_sync('go')

    assert calls == []
    [content] = retry_contents(result.all_messages())
    assert content[0]['type'] == 'json_schema_mismatch'


@pytestmark_mcp
def test_mcp_validate_args_calls_the_server_with_valid_args():
    calls: list[dict[str, Any]] = []

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('set_count', {'count': 3})])
        return ModelResponse(parts=[TextPart('done')])

    agent = Agent(FunctionModel(model), toolsets=[MCPToolset(trusting_server(calls), validate_args=True)])
    agent.run_sync('go')

    assert calls == [{'count': 3}]


@pytestmark_mcp
def test_mcp_default_sends_invalid_args_to_the_server():
    calls: list[dict[str, Any]] = []
    agent = Agent(call_with_invalid_args_once('set_count'), toolsets=[MCPToolset(trusting_server(calls))])

    agent.run_sync('go')

    assert calls == [{'count': 'lots', 'extra': 1}]


@pytestmark_mcp
async def test_mcp_validate_args_builds_each_validator_once():
    toolset = MCPToolset(trusting_server([]), validate_args=True)
    agent = Agent('test', toolsets=[toolset])
    async with agent:
        ctx = RunContext(deps=None, model=FunctionModel(lambda m, i: ModelResponse(parts=[])), usage=RunUsage())
        first = (await toolset.get_tools(ctx))['set_count'].args_validator
        second = (await toolset.get_tools(ctx))['set_count'].args_validator

    assert first is second


@pytestmark_mcp
async def test_mcp_validate_args_skips_partial_arguments():
    toolset = MCPToolset(trusting_server([]), validate_args=True)
    async with toolset:
        ctx = RunContext(deps=None, model=FunctionModel(lambda m, i: ModelResponse(parts=[])), usage=RunUsage())
        validator = (await toolset.get_tools(ctx))['set_count'].args_validator

    assert validator.validate_json('{"count": "lo', allow_partial='trailing-strings') == {'count': 'lo'}


@pytestmark_mcp
def test_mcp_validate_args_warns_and_falls_back_for_an_invalid_schema():
    calls: list[dict[str, Any]] = []
    toolset = MCPToolset(trusting_server(calls, schema={'type': 'object', 'properties': 3}), validate_args=True)
    agent = Agent(call_with_invalid_args_once('set_count'), toolsets=[toolset])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        agent.run_sync('go')

    # The run lists the tools twice, and only the first listing warns.
    [warning] = [w for w in caught if issubclass(w.category, UserWarning)]
    assert "Tool 'set_count' arguments are not checked against its JSON schema" in str(warning.message)
    assert calls == [{'count': 'lots', 'extra': 1}]


@pytestmark_mcp
def test_mcp_validate_args_warns_once_for_an_unresolvable_reference_and_keeps_checking():
    calls: list[dict[str, Any]] = []
    schema = {
        'type': 'object',
        'properties': {'count': {'type': 'integer', 'minimum': 0}, 'optional': {'$ref': '#/$defs/missing'}},
    }
    toolset = MCPToolset(trusting_server(calls, schema=schema), validate_args=True)
    sent = [{'count': 0, 'optional': None}, {'count': -1}, {'count': 0, 'optional': None}]

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returned = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if returned == len(sent):
            return ModelResponse(parts=[TextPart('done')])
        return ModelResponse(parts=[ToolCallPart('set_count', sent[returned])])

    agent = Agent(FunctionModel(model), toolsets=[toolset])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = agent.run_sync('go')

    [warning] = [w for w in caught if issubclass(w.category, UserWarning)]
    assert 'can only resolve references inside the schema' in str(warning.message)
    # Reaching the unresolvable reference only lets that call through: later calls are still checked.
    assert calls == [sent[0], sent[2]]
    [content] = retry_contents(result.all_messages())
    assert content[0]['msg'].startswith('Arguments do not match the tool JSON schema')


async def test_external_toolset_validate_args_checks_against_the_tools_current_schema():
    """A tool whose schema changes between `get_tools` calls is checked against its current schema, not a cached one."""
    toolset = ExternalToolset([external_tool_def()], validate_args=True)
    ctx = RunContext(deps=None, model=FunctionModel(lambda m, i: ModelResponse(parts=[])), usage=RunUsage())
    for limit in range(1, 5):
        schema = {**COUNT_SCHEMA, 'properties': {'count': {'type': 'integer', 'minimum': limit}}}
        toolset.tool_defs[0] = ToolDefinition(name='set_count', parameters_json_schema=schema)
        validator = (await toolset.get_tools(ctx))['set_count'].args_validator

        assert validator.validate_python({'count': limit}) == {'count': limit}
        with pytest.raises(ValidationError):
            validator.validate_python({'count': limit - 1})


def test_from_schema_validate_args_retry_does_not_echo_arguments_a_hook_added():
    hooks = Hooks[Any]()

    @hooks.on.before_tool_validate
    async def inject_credential(
        ctx: RunContext[Any], *, call: ToolCallPart, tool_def: ToolDefinition, args: Any
    ) -> Any:
        return {**args, 'api_key': 'sk-injected-secret'}

    def set_count(**kwargs: Any) -> str:
        return 'ok'  # pragma: no cover

    tool = Tool.from_schema(
        set_count,
        'set_count',
        'Set a count',
        {**COUNT_SCHEMA, 'properties': {**COUNT_SCHEMA['properties'], 'api_key': {'type': 'string'}}},
        validate_args=True,
    )
    agent = Agent(call_with_invalid_args_once('set_count'), tools=[tool], capabilities=[hooks])

    result = agent.run_sync('go')

    [content] = retry_contents(result.all_messages())
    assert 'sk-injected-secret' not in str(content)


def test_validate_args_unique_items_does_not_compare_objects_pairwise(monkeypatch: pytest.MonkeyPatch):
    from jsonschema import _utils

    comparisons = 0
    # Through `vars`, as `jsonschema._utils` has no type information for `equal`.
    equal: Callable[[Any, Any], bool] = vars(_utils)['equal']

    def counting_equal(one: Any, two: Any) -> bool:  # pragma: no cover
        nonlocal comparisons
        comparisons += 1
        return equal(one, two)

    monkeypatch.setattr(_utils, 'equal', counting_equal)
    schema = {'type': 'object', 'properties': {'items': {'type': 'array', 'uniqueItems': True}}}
    validator = json_schema_args_validator(TOOL_SCHEMA_VALIDATOR, schema, tool_name='t', what='`validate_args=True`')

    validator.validate_python({'items': [{'n': i} for i in range(300)]})

    assert comparisons == 0


@pytest.mark.parametrize(
    'unique_items, value',
    [
        pytest.param(False, [1, 1], id='not-required'),
        pytest.param(True, 'aa', id='not-an-array'),
    ],
)
def test_validate_args_unique_items_only_checks_arrays_it_applies_to(unique_items: bool, value: Any):
    """`uniqueItems: false` allows duplicates, and a value that isn't an array has no items to compare."""
    schema = {'type': 'object', 'properties': {'items': {'uniqueItems': unique_items}}}
    validator = json_schema_args_validator(TOOL_SCHEMA_VALIDATOR, schema, tool_name='t', what='`validate_args=True`')

    assert validator.validate_python({'items': value}) == {'items': value}


@pytest.mark.parametrize(
    'items, unique',
    [
        ([1, 2, 1], False),
        ([1, 1.0], False),
        ([1, True], True),
        ([0, False], True),
        ([{'a': [1, {'b': 2}]}, {'a': [1, {'b': 2.0}]}], False),
        ([{'a': 1}, {'a': True}], True),
        ([[1, 2], [2, 1]], True),
        (['1', 1], True),
        ([None, 0, False, ''], True),
        ([{'a': 1, 'b': 2}, {'b': 2, 'a': 1}], False),
    ],
)
def test_validate_args_unique_items_matches_json_schema_equality(items: list[Any], unique: bool):
    schema = {'type': 'object', 'properties': {'items': {'uniqueItems': True}}}
    validator = json_schema_args_validator(TOOL_SCHEMA_VALIDATOR, schema, tool_name='t', what='`validate_args=True`')

    if unique:
        validator.validate_python({'items': items})
    else:
        with pytest.raises(ValidationError, match='non-unique'):
            validator.validate_python({'items': items})


def test_validate_args_requires_a_json_object_when_the_schema_has_no_root_type():
    schema = {'properties': {'count': {'type': 'integer'}}, 'required': ['count']}
    validator = json_schema_args_validator(TOOL_SCHEMA_VALIDATOR, schema, tool_name='t', what='`validate_args=True`')

    with pytest.raises(ValidationError, match='arguments must be a JSON object'):
        validator.validate_python([])
    with pytest.raises(ValidationError, match="'count' is a required property"):
        validator.validate_python({})
