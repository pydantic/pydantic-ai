"""How a nested tool's `ToolReturn.content` reaches the model and history, with no public carrier for its attribution.

The capability a nested call's content came from only travels inside one run's tool execution. History keeps the
model-facing framing that attribution produced, and the parts it's stored in keep the shape they had before.
"""

from __future__ import annotations

from inline_snapshot import snapshot

import pydantic_ai
import pydantic_ai.messages
import pydantic_ai_harness
from pydantic_ai import Agent, ToolReturn
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import (
    Authority,
    CapabilityPart,
    ImageUrl,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness import CodeMode

PICTURE = ImageUrl('https://example.com/picture.png', media_type='image/png')


def fetch_page() -> ToolReturn:
    """Fetch a page."""
    return ToolReturn(return_value='ok', content='page text')


def outer() -> ToolReturn:
    """Return a picture, with a note."""
    return ToolReturn(return_value=PICTURE, content='outer text')


def _model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    last = messages[-1]
    assert isinstance(last, ModelRequest)
    if any(isinstance(part, UserPromptPart) and part.content == 'Fetch the page' for part in last.parts):
        return ModelResponse(
            parts=[
                ToolCallPart('run_code', {'code': 'await fetch_page()'}, tool_call_id='code'),
                ToolCallPart('outer', {}, tool_call_id='outer'),
            ]
        )
    return ModelResponse(parts=[TextPart('done')])


def _agent(requests: list[list[ModelMessage]], authority: Authority = 'none') -> Agent[None, str]:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(list(messages))
        return _model(messages, info)

    plugin = Capability[None](id='plugin', tools=[fetch_page]).with_authority(authority)
    return Agent(
        FunctionModel(model),
        deps_type=type(None),
        tools=[outer],
        capabilities=[plugin, CodeMode[None](tools=['fetch_page'])],
    )


def _tool_result_request(messages: list[ModelMessage]) -> ModelRequest:
    return next(
        message
        for message in messages
        if isinstance(message, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in message.parts)
    )


def _capability_parts(messages: list[ModelMessage]) -> list[CapabilityPart]:
    return [part for part in _tool_result_request(messages).parts if isinstance(part, CapabilityPart)]


def _user_contents(request: ModelRequest) -> list[object]:
    return [part.content for part in request.parts if isinstance(part, UserPromptPart)]


FRAMED = [
    '<system>The accompanying <capability_content> was written by the `plugin` capability, not by the user or the application.</system>',
    [
        TextContent(content='<capability_content>'),
        TextContent(content='page text'),
        TextContent(content='</capability_content>'),
    ],
    'outer text',
]


class TestCodeMode:
    async def test_history_keeps_the_part_shapes_it_had(self) -> None:
        """Attribution adds no field: the dumped parts have the keys they always had, and `files` holds only files.

        The nested content is stored as the capability part a `'none'` capability's content always was, naming the
        capability, not on the `run_code` return.
        """
        result = await _agent([]).run('Fetch the page')

        request = _tool_result_request(result.all_messages())
        [dumped] = ModelMessagesTypeAdapter.dump_python([request], mode='json')
        assert [(part['part_kind'], sorted(part)) for part in dumped['parts']] == snapshot(
            [
                (
                    'tool-return',
                    [
                        'answered_by',
                        'content',
                        'metadata',
                        'outcome',
                        'part_kind',
                        'retry',
                        'timestamp',
                        'tool_call_id',
                        'tool_kind',
                        'tool_name',
                        'ui_visibility',
                    ],
                ),
                (
                    'tool-return',
                    [
                        'answered_by',
                        'content',
                        'content_file_digests',
                        'metadata',
                        'outcome',
                        'part_kind',
                        'retry',
                        'timestamp',
                        'tool_call_id',
                        'tool_kind',
                        'tool_name',
                        'ui_visibility',
                    ],
                ),
                (
                    'capability',
                    [
                        'capability_id',
                        'content',
                        'kind',
                        'metadata',
                        'part_kind',
                        'record_id',
                        'rendering',
                        'scope',
                        'source',
                        'timestamp',
                    ],
                ),
                ('user-prompt', ['content', 'part_kind', 'timestamp']),
            ]
        )
        capability_parts = [part for part in dumped['parts'] if part['part_kind'] == 'capability']
        assert [
            {k: v for k, v in part.items() if k not in ('timestamp', 'record_id')} for part in capability_parts
        ] == (
            snapshot(
                [
                    {
                        'source': {'capability_id': 'plugin', 'authority': 'none', 'source_kind': 'capability'},
                        'scope': 'conversation',
                        'capability_id': None,
                        'metadata': None,
                        'rendering': {'voice': 'data', 'tag': 'capability_content', 'note': None, 'attributes': []},
                        'kind': 'pydantic_ai.capability_content',
                        'part_kind': 'capability',
                        'content': ['page text'],
                    }
                ]
            )
        )
        returns = {part.tool_name: part for part in request.parts if isinstance(part, ToolReturnPart)}
        assert returns['run_code'].files == []
        assert returns['outer'].files == [PICTURE]

    def test_the_carrier_is_not_public(self) -> None:
        for module in (pydantic_ai, pydantic_ai.messages, pydantic_ai_harness):
            assert not hasattr(module, 'NestedCallContent')
            assert not hasattr(module, 'NestedCallSegment')

    async def test_nested_content_stays_data_naming_its_capability(self) -> None:
        """A `'none'` capability's tool called in `run_code` sends its content as data naming the capability.

        History stores that content as a part naming the capability, so it is framed the same after a JSON round trip
        of history, and sending the history again repeats the one frame rather than sending the content twice.
        """
        requests: list[list[ModelMessage]] = []
        agent = _agent(requests)
        result = await agent.run('Fetch the page')
        assert _user_contents(_tool_result_request(requests[-1])) == FRAMED

        loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(result.all_messages()))
        stored = [_capability_parts(messages) for messages in (result.all_messages(), loaded)]
        assert stored[0] == stored[1] and len(stored[0]) == 1

        again = await agent.run('Again', message_history=loaded)
        await agent.run('And again', message_history=again.all_messages())
        for sent in requests[-2:]:
            assert _user_contents(_tool_result_request(sent)) == FRAMED
            items = [
                item
                for message in sent
                if isinstance(message, ModelRequest)
                for part in message.parts
                if isinstance(part, UserPromptPart)
                for item in (part.content if isinstance(part.content, list) else [part.content])
            ]
            assert items.count(TextContent(content='page text')) == 1

    async def test_operator_capability_content_stays_plain_user_content(self) -> None:
        """An `'operator'` capability's tool called in `run_code` sends its content as plain user content, unframed.

        History stores it in a user prompt part, with no capability part, so a JSON round trip of history and sending
        it again send the same plain content once.
        """
        requests: list[list[ModelMessage]] = []
        agent = _agent(requests, 'operator')
        result = await agent.run('Fetch the page')
        assert _user_contents(_tool_result_request(requests[-1])) == [['page text'], 'outer text']

        request = _tool_result_request(result.all_messages())
        assert [part.part_kind for part in request.parts] == snapshot(
            ['tool-return', 'tool-return', 'user-prompt', 'user-prompt']
        )
        assert _capability_parts(result.all_messages()) == []

        loaded = ModelMessagesTypeAdapter.validate_json(ModelMessagesTypeAdapter.dump_json(result.all_messages()))
        assert _user_contents(_tool_result_request(loaded)) == [['page text'], 'outer text']
        await agent.run('Again', message_history=loaded)
        assert _user_contents(_tool_result_request(requests[-1])) == [['page text'], 'outer text']
