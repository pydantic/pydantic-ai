import copy
import importlib
import json
import sys
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import json_repair
import pytest
from inline_snapshot import snapshot
from jsonschema import Draft202012Validator
from logfire.testing import CaptureLogfire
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
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.tools import Tool, ToolDefinition
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments
from tests.conftest import IsStr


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


@pytest.fixture(params=['standalone', 'coder'])
def capabilities(request: pytest.FixtureRequest, tmp_path: Path) -> list[AbstractCapability[object]]:
    if request.param == 'coder':
        return [Coder()]
    return [RepairToolArguments(), FileSystem(root_dir=tmp_path, content_hashes=False)]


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
    an object passes, and `RepairToolArguments`, which decodes only after validation fails, leaves it alone. *check*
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


class TestRepairToolArguments:
    async def test_dictionary_arguments(self, capabilities: list[AbstractCapability[object]], tmp_path: Path) -> None:
        model = TestModel(call_tools=['write_file'], seed=0)
        agent = Agent(model, capabilities=capabilities)
        result = await agent.run('Write a file', workspace=LocalWorkspaceBackend(working_dir=tmp_path))
        assert not any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in result.all_messages()
            for part in message.parts
        )

    @pytest.mark.parametrize('error', [ValueError, RecursionError])
    async def test_repair_failure_retries(
        self,
        capabilities: list[AbstractCapability[object]],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        error: type[Exception],
    ) -> None:
        def fail(json_str: str, *, skip_json_loads: bool, ensure_ascii: bool) -> str:
            raise error('repair failed')

        monkeypatch.setattr(json_repair, 'repair_json', fail)
        await self.test_invalid_schema_still_retries(capabilities, tmp_path, '{"path": "hello.txt",}')

    @pytest.mark.parametrize(
        'arguments',
        [
            '{"path": "hello.txt", "content": "hello"}',
            {'path': 'hello.txt', 'content': 'hello'},
            '{"path": "hello.txt", "content": "hello",}',
            "{'path': 'hello.txt', 'content': 'hello'}",
            '{"path": "hello.txt", "content": "hello"',
        ],
    )
    async def test_write_arguments(
        self, capabilities: list[AbstractCapability[object]], tmp_path: Path, arguments: str | dict[str, str]
    ) -> None:
        calls = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(parts=[ToolCallPart('write_file', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=capabilities)
        result = await agent.run('Write hello.txt', workspace=LocalWorkspaceBackend(working_dir=tmp_path))
        assert result.output == 'done'
        assert (tmp_path / 'hello.txt').read_text() == 'hello'
        assert calls == 2
        assert not any(
            isinstance(part, ToolReturnPart) and part.outcome == 'retried'
            for message in result.all_messages()
            for part in message.parts
        )

    @pytest.mark.parametrize(
        'arguments', ['{"path": "hello.txt",}', '{"path": "hello.txt"}', 'not JSON', '{"path": ' + '1' * 5_000 + '}']
    )
    async def test_invalid_schema_still_retries(
        self, capabilities: list[AbstractCapability[object]], tmp_path: Path, arguments: str
    ) -> None:
        calls = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(parts=[ToolCallPart('write_file', arguments)])
            assert any(
                isinstance(part, ToolReturnPart) and part.outcome == 'retried'
                for message in messages
                for part in message.parts
            )
            return ModelResponse(parts=[TextPart('invalid arguments')])

        agent = Agent(model_for(respond), capabilities=capabilities)
        await agent.run('Write hello.txt', workspace=LocalWorkspaceBackend(working_dir=tmp_path))
        assert not (tmp_path / 'hello.txt').exists()

    async def test_repaired_edit_preserves_code(
        self, capabilities: list[AbstractCapability[object]], tmp_path: Path
    ) -> None:
        path = tmp_path / 'hello.py'
        path.write_text('old\n')
        calls = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    parts=[
                        ToolCallPart(
                            'edit_file',
                            '{"path":"hello.py","old_text":"old\\n",'
                            '"new_text":"print(\\"日本語\\")\\npath = \\"C:\\\\tmp\\"\\n",}',
                        )
                    ]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=capabilities)
        await agent.run('Edit hello.py', workspace=LocalWorkspaceBackend(working_dir=tmp_path))
        assert path.read_text() == 'print("日本語")\npath = "C:\\tmp"\n'

    @pytest.mark.parametrize('arguments', ['{"value": "secret"}', '{"value": "secret",}', {'value': 'secret'}])
    async def test_standalone_custom_tool_and_telemetry(
        self, arguments: str | dict[str, str], capfire: CaptureLogfire
    ) -> None:
        calls = 0

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(parts=[ToolCallPart('echo', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])
        agent.instrument = InstrumentationSettings()
        received: list[str] = []

        @agent.tool_plain
        def echo(value: str) -> str:
            received.append(value)
            return value

        await agent.run('Echo')
        assert received == ['secret']
        spans = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'repair_tool_arguments']
        assert len(spans) == int(isinstance(arguments, str) and arguments.endswith(',}'))
        assert 'secret' not in str(spans)

    @pytest.mark.parametrize(
        ('stream', 'item_id'),
        [(False, 'fc_1'), (False, None), (True, None)],
        ids=['run', 'run-no-item-id', 'run_stream'],
    )
    async def test_repaired_arguments_are_written_back_to_history(self, stream: bool, item_id: str | None) -> None:
        """The repaired arguments replace the malformed ones in history, so later requests replay what ran."""
        malformed = '{"value": "secret",}'
        replayed: list[ToolCallPart] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('echo', malformed, tool_call_id='call-1', id=item_id, provider_name='openai')]
                )
            replayed.extend(part for message in messages for part in message.parts if isinstance(part, ToolCallPart))
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

        @agent.tool_plain
        def echo(value: str) -> str:
            return value

        if stream:
            async with agent.run_stream('Echo') as result:
                await result.get_output()
            history = result.all_messages()
        else:
            history = (await agent.run('Echo')).all_messages()

        calls = [part for message in history for part in message.parts if isinstance(part, ToolCallPart)]
        assert calls == replayed
        if stream:
            # `FunctionModel` streams carry no provider identity, so there's nowhere to keep the original.
            assert calls == [ToolCallPart('echo', '{"value": "secret"}', tool_call_id=IsStr())]
        else:
            assert calls == [
                ToolCallPart(
                    'echo',
                    '{"value": "secret"}',
                    tool_call_id='call-1',
                    provider_name='openai',
                    provider_details={'original_args': malformed}
                    | ({'original_id': item_id} if item_id is not None else {}),
                )
            ]

    @pytest.mark.parametrize('arguments', ['{"value": "secret"}', {'value': 'secret'}])
    async def test_valid_arguments_are_left_as_they_are(self, arguments: str | dict[str, str]) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[ToolCallPart('echo', arguments, tool_call_id='call-1', id='fc_1', provider_name='openai')]
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

        @agent.tool_plain
        def echo(value: str) -> str:
            return value

        result = await agent.run('Echo')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert calls == [ToolCallPart('echo', arguments, tool_call_id='call-1', id='fc_1', provider_name='openai')]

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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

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

    async def test_optional_model_and_malformed_json_are_both_repaired(self) -> None:
        received: list[Group | None] = []

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', '{"group": "{\\"name\\": \\"x\\"}",}')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

        @agent.tool_plain
        def take(group: Group | None) -> str:
            received.append(group)
            return 'ok'

        result = await agent.run('Go')
        assert received == [Group(name='x')]
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == ['{"group": {"name": "x"}}']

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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()], tools=[schema_checked(take, schema)])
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
            capabilities=[AddToken(), RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')
        assert received == [{'anything': 'x', 'group': {'name': 'x'}}]

    @pytest.mark.parametrize(
        ('arguments', 'spans'),
        [('{"group": "{\\"name\\": \\"x\\"}"}', 1), ('{"group": "{\\"name\\": \\"x\\"}",}', 2)],
        ids=['decode', 'repair-and-decode'],
    )
    async def test_decode_opens_a_telemetry_span(self, arguments: str, spans: int, capfire: CaptureLogfire) -> None:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', arguments)])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])
        agent.instrument = InstrumentationSettings()

        @agent.tool_plain
        def take(group: Group, n: int = 0) -> str:
            return group.name

        await agent.run('Go')
        names = [span['name'] for span in capfire.exporter.exported_spans_as_dict()]
        assert names.count('repair_tool_arguments') == spans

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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

        @agent.tool_plain
        def take(group: Group) -> str:
            raise NotImplementedError  # pragma: no cover

        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert result.output == 'done'
        assert [call.args for call in calls] == [arguments]

    async def test_arguments_an_earlier_hook_supplied_are_not_written_back(self) -> None:
        """Arguments another hook added for validation, such as a credential, are decoded but never put in history."""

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

        agent = Agent(model_for(respond), capabilities=[AddToken(), RepairToolArguments()])

        @agent.tool_plain
        def take(group: Group, token: str) -> str:
            received.append((group, token))
            return 'ok'

        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert received == [(Group(name='x'), 'secret')]
        # The model's own arguments are written back decoded; the token the hook added is not.
        assert [call.args for call in calls] == [json.dumps({'group': {'name': 'x'}})]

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

        agent = Agent(model_for(respond), capabilities=[CopyArgs(), RepairToolArguments()])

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

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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
            capabilities=[RepairToolArguments()],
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

        def take(**kwargs: object) -> str:
            received.append(kwargs)
            return 'ok'

        schema = {
            'type': 'object',
            'properties': {'group': {'type': 'object', 'properties': {'name': {'type': 'string'}}}, 'blob': {}},
        }
        agent = Agent(
            model_for(respond),
            capabilities=[AddBytes(), RepairToolArguments()],
            tools=[schema_checked(take, schema)],
        )
        await agent.run('Go')

        # The model's own arguments are decoded, and the hook's value is added to them again.
        assert received == [{'group': {'name': 'x'}, 'blob': b'secret'}]

    async def test_unparseable_repair_result_is_returned_as_is(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(json_str: str, *, skip_json_loads: bool, ensure_ascii: bool) -> str:
            return 'nope'

        monkeypatch.setattr(json_repair, 'repair_json', fail)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('take', '{bad')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

        @agent.tool_plain
        def take(group: Group) -> str:
            # `'nope'` never validates.
            return 'ok'  # pragma: no cover

        result = await agent.run('Go')
        calls = [part for message in result.all_messages() for part in message.parts if isinstance(part, ToolCallPart)]
        assert [call.args for call in calls] == ['nope']

    async def test_written_back_call_replays_to_openai_responses_without_its_item_id(self) -> None:
        """OpenAI Responses replays its stored copy of a call sent with its item ID, so the repaired one is sent without.

        The live probe on #12029 found this shape accepted: no `id`, the same `call_id`, after its reasoning item.
        """

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(
                    parts=[
                        ThinkingPart('', id='rs_1', signature='encrypted', provider_name='openai'),
                        ToolCallPart(
                            'echo', '{"value": "secret",}', tool_call_id='call-1', id='fc_1', provider_name='openai'
                        ),
                    ],
                    provider_name='openai',
                )
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])

        @agent.tool_plain
        def echo(value: str) -> str:
            return value

        history = (await agent.run('Echo')).all_messages()
        model = OpenAIResponsesModel('gpt-5', provider=OpenAIProvider(api_key='not-used'))
        _, items = await model._map_messages(  # pyright: ignore[reportPrivateUsage]
            history, OpenAIResponsesModelSettings(), ModelRequestParameters()
        )
        replayed = [item for item in items if item.get('type') in ('reasoning', 'function_call')]
        assert replayed == snapshot(
            [
                {'id': 'rs_1', 'summary': [], 'encrypted_content': 'encrypted', 'type': 'reasoning'},
                {'name': 'echo', 'arguments': '{"value":"secret"}', 'call_id': 'call-1', 'type': 'function_call'},
            ]
        )


@pytest.mark.parametrize('module', ['pydantic_ai_harness.repair_tool_arguments', 'pydantic_ai_harness.coder'])
def test_missing_json_repair_fails_at_import_with_install_hint(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    """Importing either capability without `json-repair` names the extras that install it."""
    monkeypatch.setitem(sys.modules, 'json_repair', None)
    for name in [
        name for name in sys.modules if name.startswith((module, 'pydantic_ai_harness.repair_tool_arguments'))
    ]:
        monkeypatch.delitem(sys.modules, name)
    with pytest.raises(
        ImportError,
        match=r'Install `pydantic-ai-harness\[coder\]` to use `Coder`, or `pydantic-ai-harness\[repair-tool-arguments\]`',
    ):
        importlib.import_module(module)
