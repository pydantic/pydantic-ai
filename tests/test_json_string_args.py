"""Tool arguments a model sent as JSON strings where the schema expects an object or array.

The tool manager decodes them once the arguments as sent fail validation. These tests run in-process against
`FunctionModel`: the decoding is the agent's own, decided by no provider exchange, so they aren't VCR tests.
"""

import copy
import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import replace
from typing import Annotated, Any

import pytest
from inline_snapshot import snapshot
from jsonschema import Draft202012Validator
from pydantic import BaseModel
from pydantic_core import SchemaValidator, core_schema
from referencing import Registry

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, RawToolArgs, ValidatedToolArgs, WrapToolValidateHandler
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.tools import Tool, ToolDefinition

pytestmark = pytest.mark.anyio


class Group(BaseModel):
    name: str
    tags: list[str] = []


class Outer(BaseModel):
    group: Group
    groups: list[Group]


def model_for(respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]) -> FunctionModel:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        for part in respond(messages, info).parts:
            if isinstance(part, ToolCallPart):
                arguments = part.args if isinstance(part.args, str) else part.args_as_json_str()
                yield {0: DeltaToolCall(name=part.tool_name, json_args=arguments)}
            else:
                assert isinstance(part, TextPart)
                yield part.content

    return FunctionModel(respond, stream_function=stream)


def _no_strings(arguments: dict[str, Any]) -> None:
    """Refuse string values, as a schema that types every field an object would."""
    if any(isinstance(value, str) for value in arguments.values()):
        raise ValueError('expected an object')


def _no_string_one(arguments: dict[str, Any]) -> None:
    """Refuse a string `one`, leaving `two` to the tool, as a schema checked one field at a time would."""
    if isinstance(arguments.get('one'), str):
        raise ValueError('`one` should be an object')


def _no_string_groups(arguments: dict[str, Any]) -> None:
    """Refuse a string `group` in any of `groups`, without iterating a schema's properties as `jsonschema` would."""
    if any(isinstance(item.get('group'), str) for item in arguments.get('groups', [])):
        raise ValueError('`group` should be an object')


def schema_checked(
    function: Callable[..., Any], schema: dict[str, Any], *, check: Callable[[dict[str, Any]], None] | None = None
) -> Tool[Any]:
    """A `Tool.from_schema` tool whose arguments are checked against `schema`, as a validating tool's are.

    `Tool.from_schema` itself only checks that the arguments are an object, so a JSON string where the schema expects
    an object passes, and the tool manager, which decodes only after validation fails, leaves it alone. *check*
    replaces the JSON Schema check, for a schema `jsonschema` can't check in reasonable time.
    """
    # An empty registry resolves references inside the schema and never fetches a remote one.
    validator = Draft202012Validator(schema, registry=Registry[Any]())

    def check_schema(arguments: dict[str, Any]) -> None:
        try:
            error = next(validator.iter_errors(arguments), None)  # pyright: ignore[reportUnknownMemberType]
        except Exception as e:  # a schema too deep or too malformed to check counts as a failed check
            raise ValueError(f'unchecked: {type(e).__name__}') from None
        if error is not None:
            raise ValueError(error.message)

    def checked(arguments: dict[str, Any]) -> dict[str, Any]:
        (check or check_schema)(arguments)
        return arguments

    tool = Tool.from_schema(function, name='take', description='Take', json_schema=schema)
    validating = core_schema.no_info_after_validator_function(checked, core_schema.dict_schema())
    tool.function_schema = replace(tool.function_schema, validator=SchemaValidator(validating))
    return tool


class TestJsonStringArgs:
    @pytest.mark.parametrize('stream', [False, True])
    @pytest.mark.parametrize('raw', [True, False], ids=['raw-string-args', 'parsed-dict-args'])
    async def test_json_string_object_is_decoded(self, raw: bool, stream: bool) -> None:
        arguments: str | dict[str, object] = {'group': '{"name": "x", "tags": ["a"]}', 'n': 1}
        sent = json.dumps(arguments) if raw else arguments
        received: list[Group] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('take', sent, tool_call_id='call-1', id='fc_1', provider_name='openai')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            model_for(respond),
        )

        @agent.tool_plain
        def take(group: Group, n: int) -> str:
            received.append(group)
            return 'ok'

        if stream:
            async with agent.run_stream('Go') as result:
                await result.get_output()
            history = result.all_messages()
        else:
            history = (await agent.run('Go')).all_messages()
        assert received == [Group(name='x', tags=['a'])]
        assert not any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in history
            for part in message.parts
        )
        calls = [part for message in history for part in message.parts if isinstance(part, ToolCallPart)]
        fixed = {'group': {'name': 'x', 'tags': ['a']}, 'n': 1}
        if stream:
            assert [call.args for call in calls] == [json.dumps(fixed)]
        else:
            assert calls == [
                ToolCallPart(
                    'take',
                    json.dumps(fixed) if raw else fixed,
                    tool_call_id='call-1',
                    provider_name='openai',
                    provider_details={'original_args': sent, 'original_id': 'fc_1'},
                )
            ]

    async def test_json_string_list_and_nested_model_are_decoded(self) -> None:
        received: list[tuple[list[int], Outer]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                outer = {'group': '{"name": "x"}', 'groups': ['{"name": "y"}', {'name': 'z'}]}
                return ModelResponse(parts=[ToolCallPart('take', {'numbers': '[1, 2]', 'outer': json.dumps(outer)})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            model_for(respond),
        )

        @agent.tool_plain
        def take(numbers: list[int], outer: Outer) -> str:
            received.append((numbers, outer))
            return 'ok'

        result = await agent.run('Go')
        assert received == [([1, 2], Outer(group=Group(name='x'), groups=[Group(name='y'), Group(name='z')]))]
        assert not any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in result.all_messages()
            for part in message.parts
        )

    @pytest.mark.parametrize(
        ('field', 'value'),
        [
            ('text', '{"name": "x"}'),
            ('either', '{"name": "x"}'),
            ('untyped', '{"name": "x"}'),
            ('group', 'not json'),
            ('group', '[1]'),
            ('group', '"{}"'),
            ('numbers', '{"a": 1}'),
        ],
    )
    async def test_non_decodable_strings_are_left_to_validation(self, field: str, value: str) -> None:
        arguments: dict[str, object] = {
            'text': 'a',
            'either': 'a',
            'untyped': 'a',
            'group': {'name': 'x'},
            'numbers': [],
        }
        arguments[field] = value
        seen: list[dict[str, object]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            seen.extend(
                part.args_as_dict() for message in messages for part in message.parts if isinstance(part, ToolCallPart)
            )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            model_for(respond),
        )

        @agent.tool_plain
        def take(
            text: str, either: str | Group, untyped: Annotated[object, 'any'], group: Group, numbers: list[int]
        ) -> str:
            return 'ok'

        result = await agent.run('Go')
        # Strings in `text`, `either` and `untyped` are valid input; the rest are retried by normal validation.
        retried = any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in result.all_messages()
            for part in message.parts
        )
        assert retried == (field in ('group', 'numbers'))
        assert seen == [arguments]

    async def test_nesting_too_deep_to_parse_is_left_to_validation(self) -> None:
        """A string nested too deeply to parse is left as it is, for validation to report."""
        deep = '[' * 1000 + ']' * 1000
        seen: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'name': 'x', 'numbers': deep})])
            seen.extend(
                part.args_as_dict() for message in messages for part in message.parts if isinstance(part, ToolCallPart)
            )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            model_for(respond),
        )

        @agent.tool_plain
        def take(name: str, numbers: list[int]) -> str:
            # `deep` never validates.
            return 'ok'  # pragma: no cover

        result = await agent.run('Go')
        assert any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in result.all_messages()
            for part in message.parts
        )
        assert seen == [{'name': 'x', 'numbers': deep}]

    @pytest.mark.parametrize('ref', ['#/$defs/Missing', '#/$defs/Loop', 'https://example.com/schema'])
    async def test_unresolvable_refs_are_left_alone(self, ref: str) -> None:
        schema = {
            'type': 'object',
            'properties': {'group': {'$ref': ref}},
            '$defs': {'Loop': {'$ref': '#/$defs/Loop'}},
        }
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'group': '{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')
        # Left to fail validation: the tool is never called with the string.
        assert received == []

    async def test_a_tool_that_does_not_check_its_schema_gets_the_arguments_as_sent(self) -> None:
        """A JSON string is decoded only once validation has failed, so a tool that takes it, like an MCP or frontend
        tool that doesn't check its schema, gets the string as before, and history keeps the call as sent."""
        schema = {'type': 'object', 'properties': {'group': {'type': 'object'}}}
        arguments = {'group': '{"name": "x"}'}
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[Tool.from_schema(take, name='take', description='Take', json_schema=schema)],
        )
        result = await agent.run('Go')

        assert received == [arguments]
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == [arguments]

    async def test_decoded_arguments_that_still_fail_keep_the_original_error(self) -> None:
        """Decoded arguments that fail validation too are dropped, and the model is told about what it sent."""
        schema = {
            'type': 'object',
            'properties': {'group': {'type': 'object', 'properties': {'name': {'type': 'string'}}}},
        }
        received: list[object] = []
        retries: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'group': '{"name": 1}'})])
            retries.extend(
                part.content
                for part in messages[-1].parts
                if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            )
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:  # pragma: no cover
            received.append(kwargs)
            return 'ok'

        agent = Agent(model_for(respond), tools=[schema_checked(take, schema)])
        result = await agent.run('Go')

        assert received == []
        # The error is the one for the string as sent, not for the decoded object's `name`.
        assert retries == [
            [
                {
                    'type': 'value_error',
                    'loc': [],
                    'msg': "Value error, '{\"name\": 1}' is not of type 'object'",
                    'input': {'group': '{"name": 1}'},
                }
            ]
        ]
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == [{'group': '{"name": 1}'}]

    async def test_arguments_an_outer_wrap_hook_supplied_are_decoded_but_not_written_back(self) -> None:
        """Arguments an outer `wrap_tool_validate` passes in, here with a token, aren't the model's to rewrite."""

        class AddToken(AbstractCapability[object]):
            async def wrap_tool_validate(
                self,
                ctx: RunContext[object],
                *,
                call: ToolCallPart,
                tool_def: ToolDefinition,
                args: RawToolArgs,
                handler: WrapToolValidateHandler,
            ) -> ValidatedToolArgs:
                assert isinstance(args, dict)
                return await handler({**args, 'token': 'secret'})

        schema = {
            'type': 'object',
            'properties': {'group': {'type': 'object'}, 'token': {'type': 'string'}},
        }
        arguments = {'group': '{"name": "x"}'}
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            capabilities=[AddToken()],
            tools=[schema_checked(take, schema)],
        )
        result = await agent.run('Go')

        assert received == [{'group': {'name': 'x'}, 'token': 'secret'}]
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == [arguments]

    async def test_boolean_property_schema_is_left_alone(self) -> None:
        schema = {'type': 'object', 'properties': {'anything': True, 'group': {'type': 'object'}}}
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'anything': 'x', 'group': '{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')
        assert received == [{'anything': 'x', 'group': {'name': 'x'}}]

    @pytest.mark.parametrize('union', ['anyOf', 'oneOf'])
    @pytest.mark.parametrize(
        'string_branch',
        [
            pytest.param(None, id='no-string-branch'),
            pytest.param({'type': 'string'}, id='string'),
            pytest.param({'type': ['string', 'null']}, id='several-types'),
            pytest.param({}, id='untyped'),
            pytest.param(True, id='true-schema'),
        ],
    )
    async def test_unions_decode_only_when_no_branch_takes_a_string(
        self, union: str, string_branch: dict[str, object] | bool | None
    ) -> None:
        """A branch that could take the string, typed `string`, with several types, untyped or `true`, leaves it as sent."""
        branches: list[dict[str, object] | bool] = [{'type': 'null'}, {'$ref': '#/$defs/Group'}]
        if string_branch is not None:
            branches.append(string_branch)
        schema = {
            'type': 'object',
            'properties': {'group': {union: branches}},
            '$defs': {'Group': {'type': 'object', 'properties': {'name': {'type': 'string'}}}},
        }
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'group': '{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')
        assert received == [{'group': {'name': 'x'} if string_branch is None else '{"name": "x"}'}]

    async def test_a_union_decodes_only_its_one_object_branch(self) -> None:
        """A union with one object branch decodes a string for it; with two, the branch can't be told, so it's left."""
        group = {'type': 'object', 'properties': {'name': {'type': 'string'}}}
        schema = {
            'type': 'object',
            'properties': {
                'one': {'anyOf': [{'type': 'null'}, group]},
                'two': {'anyOf': [group, {'type': 'array'}]},
            },
        }
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'one': '{"name": "x"}', 'two': '{"name": "y"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema, check=_no_string_one)],
        )
        await agent.run('Go')

        assert received == [{'one': {'name': 'x'}, 'two': '{"name": "y"}'}]

    @pytest.mark.parametrize(
        ('loop', 'decoded'),
        [
            ({'$ref': '#/$defs/Loop'}, False),
            ({'anyOf': [{'$ref': '#/$defs/Loop'}, {'type': 'null'}]}, False),
            ({'type': 'null'}, True),
        ],
        ids=['direct', 'through-a-union', 'no-cycle'],
    )
    async def test_cyclic_ref_in_a_union_is_left_alone(self, loop: dict[str, object], decoded: bool) -> None:
        """A union whose other branch is an object decodes only when the cyclic branch is not a cycle."""
        schema = {
            'type': 'object',
            'properties': {'x': {'anyOf': [{'$ref': '#/$defs/Loop'}, {'$ref': '#/$defs/Group'}]}},
            '$defs': {'Loop': loop, 'Group': {'type': 'object', 'properties': {'name': {'type': 'string'}}}},
        }
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'x': '{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')
        assert received == ([{'x': {'name': 'x'}}] if decoded else [])

    async def test_unions_reaching_a_definition_along_many_paths_resolve_each_once(self) -> None:
        """Each of 40 nested unions refers to the next definition twice: resolved per path, that is 2**39 walks."""
        defs: dict[str, object] = {
            f'A{i}': {'anyOf': [{'$ref': f'#/$defs/A{i + 1}'}, {'$ref': f'#/$defs/A{i + 1}'}]} for i in range(40)
        }
        defs['A40'] = {'type': 'object'}
        schema = {'type': 'object', 'properties': {'x': {'$ref': '#/$defs/A0'}}, '$defs': defs}
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'x': '{}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema, check=_no_strings)],
        )
        await agent.run('Go')
        # The union is resolved once, unsure, so the string is left to fail validation: the tool is never called.
        assert received == []

    async def test_arguments_nested_too_deep_to_decode_are_left_as_they_are(self) -> None:
        """Arguments nested deeper than the decoder can walk through a recursive schema are left alone, not a crash."""
        schema = {
            'type': 'object',
            'properties': {'node': {'$ref': '#/$defs/Node'}},
            '$defs': {'Node': {'type': 'object', 'properties': {'child': {'$ref': '#/$defs/Node'}}}},
        }
        node: dict[str, object] = {}
        for _ in range(600):
            node = {'child': node}
        arguments = json.dumps({'node': node})

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        # The tool is only here for its schema: the too-deep arguments never reach the function.
        def take(**kwargs: object) -> str:
            return 'ok'  # pragma: no cover

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert result.output == 'done'
        assert [call.args for call in calls] == [arguments]

    async def test_string_holding_a_lone_surrogate_is_left_undecoded(self) -> None:
        """A JSON string whose escapes hold a lone surrogate can't be written back as text: it fails validation instead."""
        arguments = json.dumps({'group': r'{"name": "\ud800"}'})

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            model_for(respond),
        )

        @agent.tool_plain
        def take(group: Group) -> str:
            raise NotImplementedError  # pragma: no cover

        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert result.output == 'done'
        assert [call.args for call in calls] == [arguments]

    async def test_arguments_an_earlier_hook_supplied_are_not_written_back(self) -> None:
        """Arguments another hook supplied for validation, such as with a credential, are decoded but not put in history.

        What was decoded isn't the model's own arguments, so history keeps the call as the model sent it.
        """

        class AddToken(AbstractCapability[object]):
            async def before_tool_validate(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
            ) -> RawToolArgs:
                assert isinstance(args, str)
                return json.dumps({**json.loads(args), 'token': 'secret'})

        arguments = json.dumps({'group': json.dumps({'name': 'x'})})
        received: list[tuple[Group, str]] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[AddToken()])

        @agent.tool_plain
        def take(group: Group, token: str) -> str:
            received.append((group, token))
            return 'ok'

        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert received == [(Group(name='x'), 'secret')]
        assert [call.args for call in calls] == [arguments]

    async def test_arguments_copied_by_an_earlier_stage_are_still_written_back(self) -> None:
        """Each tool call stage works on its own copy of the arguments, so equal content, not identity, means unchanged."""

        class CopyArgs(AbstractCapability[object]):
            async def before_tool_validate(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
            ) -> RawToolArgs:
                return copy.deepcopy(args)

        arguments = {'group': json.dumps({'name': 'x'}), 'n': 1}

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[CopyArgs()])

        @agent.tool_plain
        def take(group: Group, n: int) -> str:
            return 'ok'

        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == [{'group': {'name': 'x'}, 'n': 1}]

    @pytest.mark.parametrize('raw', [True, False], ids=['raw-string-args', 'parsed-dict-args'])
    async def test_json_string_with_a_non_finite_number_is_left_for_validation(self, raw: bool) -> None:
        """`1e400` decodes to `inf`, which history can't serialize as JSON, so the string is left as it is."""
        arguments: dict[str, object] = {'items': '[1e400]', 'n': 1}
        sent = json.dumps(arguments) if raw else arguments

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', sent, tool_call_id='call-1')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(
            model_for(respond),
        )

        @agent.tool_plain
        def take(items: list[int], n: int) -> str:
            raise NotImplementedError  # pragma: no cover

        result = await agent.run('Go')
        history = result.all_messages()
        calls = [part for message in history for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == [sent]
        assert [
            part.outcome
            for message in history
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
        ] == ['retried']
        json.dumps([call.args_as_dict() for call in calls], allow_nan=False)

    async def test_decoding_does_not_scan_the_schema_properties_for_each_object(self) -> None:
        """The work follows the arguments, not schema size times object count, as a client-supplied schema may be huge."""
        scanned: list[str] = []

        class CountingProperties(Mapping[str, object]):
            """Properties that record a scan: the decoder may look keys up, but must not iterate them."""

            def __init__(self, data: dict[str, object]) -> None:
                self.data = data

            def __getitem__(self, key: str) -> object:
                return self.data[key]

            # Never reached, as the decoder must not scan the properties; reaching them fails the assertion below.
            def __iter__(self) -> Iterator[str]:  # pragma: no cover
                scanned.extend(self.data)
                return iter(self.data)

            def __len__(self) -> int:  # pragma: no cover
                scanned.extend(self.data)
                return len(self.data)

        data: dict[str, object] = {f'p{i}': {'type': 'string'} for i in range(1000)}
        data['group'] = {'type': 'object', 'properties': {'name': {'type': 'string'}}}
        schema = {
            'type': 'object',
            'properties': {
                'groups': {'type': 'array', 'items': {'type': 'object', 'properties': CountingProperties(data)}}
            },
        }
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'groups': [{'group': '{"name": "x"}'}] * 100})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema, check=_no_string_groups)],
        )
        await agent.run('Go')

        assert received == [{'groups': [{'group': {'name': 'x'}}] * 100}]
        assert scanned == []

    @pytest.mark.parametrize(
        'schema',
        [
            pytest.param({'type': 'object', 'properties': None}, id='properties-null'),
            pytest.param(
                {'type': 'object', 'properties': {'group': {'$ref': '#/$defs/G'}}, '$defs': []}, id='defs-list'
            ),
        ],
    )
    async def test_a_malformed_schema_leaves_the_arguments_as_they_are(self, schema: dict[str, object]) -> None:
        """A client-supplied schema, like a frontend tool's, can give a node a shape JSON Schema doesn't: no repair."""
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'group': '{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')

        assert received == []

    async def test_decoded_arguments_too_deep_for_history_are_left_as_they_are(self) -> None:
        """An object and a JSON string inside it can each be shallow enough, but together too deep for history to save."""
        defs = {
            'Node': {'type': 'object', 'properties': {'n': {'anyOf': [{'$ref': '#/$defs/Node'}, {'type': 'null'}]}}}
        }
        schema = {'type': 'object', 'properties': {'n': {'$ref': '#/$defs/Node'}}, '$defs': defs}

        def nested(depth: int, leaf: object = None) -> object:
            value = leaf
            for _ in range(depth):
                value = {'n': value}
            return value

        arguments = {'n': nested(150, json.dumps(nested(150)))}
        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        agent = Agent(
            model_for(respond),
            tools=[schema_checked(take, schema)],
        )
        result = await agent.run('Go')

        assert received == []
        ModelMessagesTypeAdapter.dump_json(result.all_messages())

    async def test_arguments_an_earlier_hook_supplied_that_json_cant_carry_are_left_as_they_are(self) -> None:
        """A value JSON has no type for, like `bytes` another hook added, doesn't abort the run: no decoding."""

        class AddBytes(AbstractCapability[object]):
            async def before_tool_validate(
                self, ctx: RunContext[object], *, call: ToolCallPart, tool_def: ToolDefinition, args: RawToolArgs
            ) -> RawToolArgs:
                assert isinstance(args, dict)
                return {**args, 'blob': b'secret'}

        received: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'group': '{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        def take(**kwargs: object) -> str:  # pragma: no cover
            received.append(kwargs)
            return 'ok'

        schema = {
            'type': 'object',
            'properties': {'group': {'type': 'object', 'properties': {'name': {'type': 'string'}}}, 'blob': {}},
        }
        agent = Agent(
            model_for(respond),
            capabilities=[AddBytes()],
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')

        # Arguments history couldn't carry aren't decoded, so the call fails validation as it would without decoding.
        assert received == []

    @pytest.mark.parametrize('stream', [False, True])
    async def test_whole_arguments_sent_as_one_json_string_are_decoded(self, stream: bool) -> None:
        """Arguments sent as a JSON string holding the arguments object, encoded twice, run with that object."""
        received: list[Group] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', json.dumps(json.dumps({'name': 'x', 'tags': ['a']})))])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond))

        @agent.tool_plain
        def take(group: Group) -> str:
            received.append(group)
            return 'ok'

        if stream:
            async with agent.run_stream('Go') as result:
                await result.get_output()
            messages = result.all_messages()
        else:
            messages = (await agent.run('Go')).all_messages()

        assert received == [Group(name='x', tags=['a'])]
        calls = [part for message in messages for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == ['{"name": "x", "tags": ["a"]}']

    async def test_a_json_string_after_leading_whitespace_is_decoded(self) -> None:
        received: list[Group] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', {'group': ' \n{"name": "x"}'})])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond))

        @agent.tool_plain
        def take(group: Group, note: str = '') -> str:
            received.append(group)
            return 'ok'

        await agent.run('Go')
        assert received == [Group(name='x')]

    async def test_empty_arguments_that_fail_validation_are_retried(self) -> None:
        retries: list[object] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', '')])
            retries.extend(
                part.content
                for part in messages[-1].parts
                if isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond))

        @agent.tool_plain
        def take(group: Group) -> str:  # pragma: no cover
            return 'ok'

        await agent.run('Go')
        assert retries == snapshot([[{'type': 'missing', 'loc': ['name'], 'msg': 'Field required', 'input': {}}]])
