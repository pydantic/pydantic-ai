import importlib
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import json_repair
import pytest
from inline_snapshot import snapshot
from logfire.testing import CaptureLogfire

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ThinkingPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.openai import OpenAIResponsesModel, OpenAIResponsesModelSettings
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.workspaces import LocalWorkspaceBackend
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.repair_tool_arguments import RepairToolArguments
from tests.conftest import IsStr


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


REPAIR_ATTRIBUTES = ('gen_ai.tool.', 'pydantic_ai.repair_tool_arguments.', 'pydantic_ai.capability.namespace')
"""Prefixes of the attributes `RepairToolArguments` sets on its span, and its namespace (its id is random)."""


@pytest.fixture(params=['standalone', 'coder'])
def capabilities(request: pytest.FixtureRequest, tmp_path: Path) -> list[AbstractCapability[object]]:
    if request.param == 'coder':
        return [Coder()]
    return [RepairToolArguments(), FileSystem(root_dir=tmp_path, content_hashes=False)]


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
                return ModelResponse(parts=[ToolCallPart('echo', arguments, tool_call_id='call-1')])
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
        assert [
            {key: value for key, value in span['attributes'].items() if key.startswith(REPAIR_ATTRIBUTES)}
            for span in spans
        ] == (
            [
                {
                    'gen_ai.tool.name': 'echo',
                    'gen_ai.tool.call.id': 'call-1',
                    'pydantic_ai.repair_tool_arguments.outcome': 'repaired',
                    'pydantic_ai.capability.namespace': 'repair_tool_arguments',
                }
            ]
            if isinstance(arguments, str) and arguments.endswith(',}')
            else []
        )
        assert 'secret' not in str(spans)

    async def test_failed_repair_span_records_outcome(
        self, capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(json_str: str, *, skip_json_loads: bool, ensure_ascii: bool) -> str:
            raise ValueError('repair failed')

        monkeypatch.setattr(json_repair, 'repair_json', fail)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('echo', '{"value": "secret",}', tool_call_id='call-1')])
            return ModelResponse(parts=[TextPart('done')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])
        agent.instrument = InstrumentationSettings()

        @agent.tool_plain
        def echo(value: str) -> str:
            return value  # pragma: no cover

        await agent.run('Echo')
        spans = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'repair_tool_arguments']
        assert [
            {key: value for key, value in span['attributes'].items() if key.startswith(REPAIR_ATTRIBUTES)}
            for span in spans
        ] == [
            {
                'gen_ai.tool.name': 'echo',
                'gen_ai.tool.call.id': 'call-1',
                'pydantic_ai.repair_tool_arguments.outcome': 'failed',
                'pydantic_ai.capability.namespace': 'repair_tool_arguments',
            }
        ]

    @pytest.mark.parametrize('include_content', [True, False])
    async def test_an_escaping_repair_error_keeps_its_message_out_without_content(
        self, capfire: CaptureLogfire, monkeypatch: pytest.MonkeyPatch, include_content: bool
    ) -> None:
        """An error the repair doesn't expect fails the span; its message, which can quote arguments, needs content."""

        def fail(json_str: str, *, skip_json_loads: bool, ensure_ascii: bool) -> str:
            raise TypeError(f'cannot repair {json_str}')

        monkeypatch.setattr(json_repair, 'repair_json', fail)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('echo', '{"value": "secret",}', tool_call_id='call-1')])

        agent = Agent(model_for(respond), capabilities=[RepairToolArguments()])
        agent.instrument = InstrumentationSettings(include_content=include_content)

        @agent.tool_plain
        def echo(value: str) -> str:
            return value  # pragma: no cover

        with pytest.raises(TypeError, match='cannot repair'):
            await agent.run('Echo')
        [span] = [span for span in capfire.exporter.exported_spans_as_dict() if span['name'] == 'repair_tool_arguments']
        assert span['attributes']['error.type'] == 'TypeError'
        assert ('secret' in str(span)) is include_content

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
