"""What the UI adapters report for a request body that fails validation.

Not VCR tests: request validation makes no model request.
"""

from __future__ import annotations

import json
from collections import UserDict
from collections.abc import Callable, Iterator
from contextlib import suppress
from enum import Enum
from itertools import product
from types import SimpleNamespace
from typing import Literal, NotRequired, get_args

import pytest
from inline_snapshot import snapshot
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import Agent
from pydantic_ai._utils import is_list, is_str_dict
from pydantic_ai.messages import UserPromptPart
from pydantic_ai.models.test import TestModel

from .conftest import IsDatetime, try_import

with try_import() as imports_successful:
    from ag_ui.core import (
        ActivityMessage,
        AssistantMessage,
        FunctionCall,
        RunAgentInput,
        TextInputContent,
        ToolCall,
        ToolMessage,
        UserMessage,
    )
    from starlette.requests import Request

    from pydantic_ai.ui._web.api import ChatRequestExtra
    from pydantic_ai.ui.ag_ui import AGUIAdapter, _fail_fast
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter, _fail_fast as _vercel_fail_fast
    from pydantic_ai.ui.vercel_ai.request_types import (
        DataUIPart,
        SubmitMessage,
        TextUIPart,
        ToolApprovalResponded,
        ToolInputAvailablePart,
        ToolOutputDeniedPart,
        UIMessage,
        UIMessagePart,
    )

pytestmark = pytest.mark.skipif(not imports_successful(), reason='ag-ui-protocol or starlette not installed')


def agui_body(**fields: object) -> bytes:
    body: dict[str, object] = {'threadId': 't', 'runId': 'r', 'state': None, 'messages': [], 'tools': [], 'context': []}
    return json.dumps({**body, 'forwardedProps': None, **fields}).encode()


def vercel_body(*messages: object) -> bytes:
    return json.dumps({'trigger': 'submit-message', 'id': 'c', 'messages': messages}).encode()


def vercel_part(**part: object) -> bytes:
    return vercel_body({'id': 'm', 'role': 'assistant', 'parts': [part]})


class Error(TypedDict):
    type: str
    loc: list[int | str]
    msg: str
    input: NotRequired[object]


errors_ta = TypeAdapter(list[Error])


async def post(
    adapter: type[AGUIAdapter[None, str] | VercelAIAdapter[None, str]], body: bytes
) -> tuple[int, list[Error]]:
    async def receive() -> dict[str, object]:
        return {'type': 'http.request', 'body': body}

    scope = {'type': 'http', 'method': 'POST', 'headers': [(b'content-type', b'application/json')]}
    response = await adapter.dispatch_request(Request(scope, receive), agent=Agent(TestModel()))
    return response.status_code, errors_ta.validate_json(bytes(response.body))


@pytest.mark.parametrize(
    'body',
    [
        pytest.param(agui_body(messages=[1, 2, 3]), id='messages'),
        pytest.param(agui_body(tools=[1, 2, 3]), id='tools'),
        pytest.param(agui_body(context=[1, 2, 3]), id='context'),
        pytest.param(agui_body(messages=[{'id': 'm', 'role': 'assistant', 'toolCalls': [1, 2, 3]}]), id='tool-calls'),
        # The unknown role is skipped, and what is left is validated again.
        pytest.param(agui_body(messages=[{'id': 'm', 'role': 'hologram'}, 1, 2, 3]), id='after-skipping'),
    ],
)
async def test_ag_ui_reports_the_first_invalid_item_of_a_list(body: bytes) -> None:
    status, errors = await post(AGUIAdapter, body)

    assert status == 422
    assert [error['loc'][-1] for error in errors] == [0]


def lists(schema: object) -> Iterator[dict[str, object]]:
    if is_str_dict(schema):
        if schema.get('type') == 'list':
            yield schema
        for value in schema.values():
            yield from lists(value)
    elif is_list(schema):
        for value in schema:
            yield from lists(value)


@pytest.mark.parametrize('validator', ['ag-ui', 'ag-ui-enqueued', 'vercel-ai', 'vercel-ai-enqueued', 'web-chat'])
def test_every_list_a_client_sends_fails_fast(validator: str) -> None:
    """A list without `fail_fast` costs one error per invalid item."""
    schemas = {
        'ag-ui': lambda: _fail_fast._FailFastRunAgentInput.__pydantic_core_schema__,  # pyright: ignore[reportPrivateUsage]
        'ag-ui-enqueued': lambda: _fail_fast._messages_ta.core_schema,  # pyright: ignore[reportPrivateUsage]
        'vercel-ai': lambda: _vercel_fail_fast._request_data_ta.core_schema,  # pyright: ignore[reportPrivateUsage]
        'vercel-ai-enqueued': lambda: _vercel_fail_fast._messages_ta.core_schema,  # pyright: ignore[reportPrivateUsage]
        'web-chat': lambda: ChatRequestExtra.__pydantic_core_schema__,
    }
    found = list(lists(schemas[validator]()))

    assert found
    assert [item for item in found if not item.get('fail_fast')] == []


async def test_ag_ui_reports_the_first_invalid_content_item() -> None:
    status, errors = await post(AGUIAdapter, agui_body(messages=[{'id': 'm', 'role': 'user', 'content': [1, 2, 3]}]))

    assert status == 422
    # One error for `content` not being a string, one for the first item of the list.
    assert [error['loc'][-1] for error in errors] == ['str', 0]


def test_ag_ui_parsed_request_is_made_of_the_public_classes() -> None:
    run_input = AGUIAdapter.build_run_input(
        agui_body(
            messages=[
                {'id': '1', 'role': 'user', 'content': 'hi'},
                {'id': '2', 'role': 'assistant', 'content': 'hello'},
                {'id': '3', 'role': 'tool', 'toolCallId': 'c', 'content': 'ok'},
            ]
        )
    )

    assert type(run_input) is RunAgentInput
    assert run_input.messages == [
        UserMessage(id='1', content='hi'),
        AssistantMessage(id='2', content='hello'),
        ToolMessage(id='3', tool_call_id='c', content='ok'),
    ]


def test_ag_ui_parsed_request_keeps_tool_call_ids() -> None:
    body = agui_body(
        messages=[
            {
                'id': '1',
                'role': 'assistant',
                'toolCalls': [{'id': 'c', 'type': 'function', 'function': {'name': 'delete', 'arguments': '{}'}}],
            },
            {'id': '2', 'role': 'tool', 'toolCallId': 'c', 'content': 'ok'},
        ],
    )

    assert AGUIAdapter.build_run_input(body) == RunAgentInput(
        thread_id='t',
        run_id='r',
        state=None,
        messages=[
            AssistantMessage(
                id='1', tool_calls=[ToolCall(id='c', function=FunctionCall(name='delete', arguments='{}'))]
            ),
            ToolMessage(id='2', tool_call_id='c', content='ok'),
        ],
        tools=[],
        context=[],
        forwarded_props=None,
    )


def test_vercel_ai_parsed_request_keeps_a_denied_tool_call() -> None:
    body = vercel_part(
        type='tool-delete',
        toolCallId='c',
        state='output-denied',
        input={'path': 'a'},
        approval={'id': 'approval-c', 'approved': False, 'reason': 'no'},
    )

    denied = ToolOutputDeniedPart(
        type='tool-delete',
        tool_call_id='c',
        input={'path': 'a'},
        approval=ToolApprovalResponded(id='approval-c', approved=False, reason='no'),
    )
    assert VercelAIAdapter.build_run_input(body) == SubmitMessage(
        id='c', messages=[UIMessage(id='m', role='assistant', parts=[denied])]
    )


@pytest.mark.parametrize(
    'body',
    [
        pytest.param(vercel_body(1, 2, 3), id='messages'),
        pytest.param(vercel_body({'id': 'm', 'role': 'user', 'parts': [1, 2, 3]}), id='parts'),
        pytest.param(vercel_part(type='hologram'), id='unknown-type'),
        pytest.param(vercel_part(type=5), id='non-string-type'),
        pytest.param(vercel_part(type='tool-x', toolCallId='c', state=['input-streaming']), id='non-string-state'),
    ],
)
async def test_vercel_ai_reports_one_error(body: bytes) -> None:
    status, errors = await post(VercelAIAdapter, body)

    assert status == 422
    assert [error['loc'][-1] for error in errors] == [0]


async def test_vercel_ai_reports_an_unknown_part_type() -> None:
    status, errors = await post(VercelAIAdapter, vercel_part(type='hologram'))

    assert status == 422
    assert [(error['type'], error['loc']) for error in errors] == snapshot(
        [('union_tag_invalid', ['submit-message', 'messages', 0, 'parts', 0])]
    )


async def test_vercel_ai_validates_a_part_against_one_model() -> None:
    status, errors = await post(VercelAIAdapter, vercel_part(type='tool-x', state='approval-responded'))

    assert status == 422
    assert [error['loc'] for error in errors] == snapshot(
        [['submit-message', 'messages', 0, 'parts', 0, 'tool:approval-responded', 'toolCallId']]
    )


@pytest.mark.parametrize(
    ('fields', 'state'),
    [
        ({}, 'input-streaming'),
        ({'output': 1}, 'output-available'),
        ({'preliminary': True}, 'output-available'),
        ({'resultProviderMetadata': {}}, 'output-available'),
        ({'result_provider_metadata': {}}, 'output-available'),
        ({'errorText': 'e'}, 'output-error'),
        ({'error_text': 'e'}, 'output-error'),
    ],
)
def test_vercel_ai_tool_part_without_a_state(fields: dict[str, object], state: str) -> None:
    run_input = VercelAIAdapter.build_run_input(vercel_part(type='tool-x', toolCallId='c', **fields))

    part = run_input.messages[0].parts[0]
    assert getattr(part, 'state') == state


def test_vercel_ai_rejects_a_part_that_is_not_one_of_the_part_models() -> None:
    body = vercel_body({'id': 'm', 'role': 'user', 'parts': [{'type': 'text', 'text': 'a'}, 1]})

    with pytest.raises(ValidationError) as exc_info:
        VercelAIAdapter.build_run_input(body)

    assert [(error['type'], error['loc'][-1]) for error in exc_info.value.errors()] == [('union_tag_not_found', 1)]


@pytest.mark.parametrize(
    ('count', 'expected'),
    [
        pytest.param(
            10,
            snapshot(
                [
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key0'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key1'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key2'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key3'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key4'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key5'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key6'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key7'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key8'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                    {
                        'type': 'extra_forbidden',
                        'loc': ['submit-message', 'messages', 0, 'parts', 0, 'text', 'key9'],
                        'msg': 'Extra inputs are not permitted',
                        'input': 1,
                    },
                ]
            ),
            id='listed',
        ),
        pytest.param(
            11, snapshot([{'type': 'too_many_errors', 'loc': [], 'msg': '11 validation errors'}]), id='counted'
        ),
    ],
)
async def test_error_list_is_replaced_by_a_count_above_ten(count: int, expected: list[Error]) -> None:
    extra = {f'key{i}': 1 for i in range(count)}

    status, errors = await post(VercelAIAdapter, vercel_part(type='text', text='hi', **extra))

    assert status == 422
    assert errors == expected


class _UserDict(UserDict[str, object]):
    pass


class _State(str, Enum):  # noqa: UP042  # `StrEnum` formats as its value, which would hide the case
    AVAILABLE = 'input-available'


@pytest.mark.parametrize(
    'part',
    [
        pytest.param({}, id='empty'),
        pytest.param({'text': 'a'}, id='text'),
        pytest.param({'text': 'a', 'id': 'r'}, id='reasoning'),
        pytest.param({'sourceId': 's', 'url': 'u'}, id='source-url'),
        pytest.param({'source_id': 's', 'mediaType': 'a/b', 'title': 't'}, id='source-document'),
        pytest.param({'mediaType': 'a/b', 'url': 'u'}, id='file'),
        pytest.param({'toolName': 'n', 'toolCallId': 'c'}, id='dynamic-tool'),
        pytest.param({'tool_name': 'n', 'tool_call_id': 'c', 'input': 1, 'output': 2}, id='dynamic-tool-output'),
        pytest.param({'type': 'tool-x', 'toolCallId': 'c', 'state': _State.AVAILABLE}, id='enum-state'),
    ],
)
def test_vercel_ai_part_is_read_like_the_plain_union(part: dict[str, object]) -> None:
    """`type` has a default on most part models, so a part may leave it out."""
    _assert_same_as_plain_union(part)

    (parsed,) = VercelAIAdapter.build_run_input(vercel_part(**part)).messages[0].parts
    expected = TypeAdapter(UIMessagePart).validate_json(json.dumps(part))
    assert type(parsed) is type(expected)
    assert parsed.model_fields_set == expected.model_fields_set
    assert parsed == expected


def test_vercel_ai_part_without_type_or_state_is_read_like_the_plain_union_for_every_field() -> None:
    """The request path infers a missing `type` or `state` from the other fields.

    A new field on a part model that the inference misses fails here.
    """
    plain = TypeAdapter(UIMessagePart)
    # None of these fits every field, so each field is tried with all of them.
    samples: list[object] = ['a', 'json', 'done', True, {}, {'id': 'a'}, None]
    for model in get_args(UIMessagePart):
        accepted = {'type', 'state'}
        fields = model.model_fields
        base: dict[str, object] = {f.alias or name: 'a' for name, f in fields.items() if f.is_required()}
        if 'type' in base:
            base['type'] = 'data-x' if model is DataUIPart else 'tool-x'
        for name, field in fields.items():
            alias = field.alias or name
            # A minimal `model` part with this one field set, under each of its keys.
            for key, value in product((name, alias), samples):
                part = {**{k: v for k, v in base.items() if k not in (name, alias)}, key: value}
                with suppress(ValidationError):
                    model.model_validate_json(json.dumps(part))
                    accepted.add(name)
                for omitted in ({'type'}, {'state'}, {'type', 'state'}):
                    sent = {k: v for k, v in part.items() if k not in omitted}
                    try:
                        expected = plain.validate_json(json.dumps(sent))
                    except ValidationError:
                        with pytest.raises(ValidationError):
                            VercelAIAdapter.build_run_input(vercel_part(**sent))
                        continue
                    (actual,) = VercelAIAdapter.build_run_input(vercel_part(**sent)).messages[0].parts
                    assert type(actual) is type(expected), sent
                    assert actual.model_fields_set == expected.model_fields_set, sent
                    assert actual == expected, sent
        assert accepted >= model.model_fields.keys(), f'no sample value fits a field of {model.__name__}'


def _reassigned_state() -> ToolInputAvailablePart:
    part = ToolInputAvailablePart(type='tool-x', tool_call_id='c')
    setattr(part, 'state', 'approval-requested')
    return part


def _subclass_with_its_own_type() -> object:
    class Chart(DataUIPart):
        type: str = 'chart'

    return Chart(data=1)


@pytest.mark.parametrize(
    'make_part',
    [
        pytest.param(_subclass_with_its_own_type, id='subclass-with-its-own-type'),
        pytest.param(_reassigned_state, id='reassigned-state'),
        pytest.param(lambda: TextUIPart.model_construct(text='a'), id='model-construct'),
        pytest.param(lambda: _UserDict(text='a'), id='mapping'),
    ],
)
def test_vercel_ai_python_part_is_read_like_the_plain_union(make_part: Callable[[], object]) -> None:
    _assert_same_as_plain_union(make_part())


@pytest.mark.parametrize(
    'attributes',
    [
        pytest.param({'text': 'a'}, id='text'),
        pytest.param({'type': 'tool-x', 'tool_call_id': 'c'}, id='tool-without-state'),
    ],
)
def test_vercel_ai_part_read_from_attributes(attributes: dict[str, object]) -> None:
    _assert_same_as_plain_union(SimpleNamespace(**attributes), from_attributes=True)


def _assert_same_as_plain_union(part: object, *, from_attributes: bool = False) -> None:
    expected = TypeAdapter(UIMessagePart).validate_python(part, from_attributes=from_attributes)
    message = UIMessage.model_validate({'id': 'm', 'role': 'user', 'parts': [part]}, from_attributes=from_attributes)

    (actual,) = message.parts
    assert type(actual) is type(expected)
    assert actual.model_fields_set == expected.model_fields_set
    assert actual.model_dump(mode='json') == expected.model_dump(mode='json')


def test_vercel_ai_message_dumped_without_defaults_loads_again() -> None:
    message = UIMessage(id='m', role='user', parts=[TextUIPart(text='a')])

    assert UIMessage.model_validate_json(message.model_dump_json(exclude_defaults=True)) == message


@pytest.mark.parametrize(
    ('part', 'expected'),
    [
        pytest.param(
            {'text': 'a', 'state': 1},
            snapshot([('literal_error', ['submit-message', 'messages', 0, 'parts', 0, 'text', 'state'])]),
            id='bad-state',
        ),
        pytest.param(
            {f'key{i}': 1 for i in range(3)},
            snapshot(
                [
                    ('extra_forbidden', ['submit-message', 'messages', 0, 'parts', 0, 'step-start', 'key0']),
                    ('extra_forbidden', ['submit-message', 'messages', 0, 'parts', 0, 'step-start', 'key1']),
                    ('extra_forbidden', ['submit-message', 'messages', 0, 'parts', 0, 'step-start', 'key2']),
                ]
            ),
            id='unknown-keys',
        ),
    ],
)
async def test_vercel_ai_part_without_a_type_is_validated_against_one_model(
    part: dict[str, object], expected: list[tuple[str, list[int | str]]]
) -> None:
    status, errors = await post(VercelAIAdapter, vercel_part(**part))

    assert status == 422
    assert [(error['type'], error['loc']) for error in errors] == expected


@pytest.mark.parametrize('as_list', [False, True], ids=['text', 'content-list'])
def test_ag_ui_enqueued_messages_accept_message_instances(as_list: bool) -> None:
    """A history built in Python can hold message instances in the activity."""
    message = UserMessage(id='u', content=[TextInputContent(type='text', text='hi')] if as_list else 'hi')
    activity = ActivityMessage(id='a', activity_type='pydantic_ai_enqueued_messages', content={'messages': [message]})

    loaded = AGUIAdapter.load_messages([activity])

    assert [(message.parts, message.metadata) for message in loaded] == _loaded_user_prompt('hi', ui_message_id='u')


def _loaded_user_prompt(
    content: str, *, ui_message_id: str, app_metadata: dict[object, object] | None = None
) -> list[tuple[list[UserPromptPart], dict[object, object]]]:
    """What the enqueued-message tests load, as each message's parts and metadata: one user prompt."""
    metadata = {**(app_metadata or {}), '__pydantic_ai__': {'ui_message_id': ui_message_id}}
    return [([UserPromptPart(content=content, timestamp=IsDatetime())], metadata)]


def test_vercel_ai_public_json_schema_is_the_plain_union() -> None:
    """The bounded request checks don't reach the schema a client validates its messages against."""
    assert UIMessage.model_json_schema()['properties'] == snapshot(
        {
            'id': {'title': 'Id', 'type': 'string'},
            'role': {'enum': ['system', 'user', 'assistant'], 'title': 'Role', 'type': 'string'},
            'metadata': {'anyOf': [{}, {'type': 'null'}], 'default': None, 'title': 'Metadata'},
            'parts': {
                'items': {
                    'anyOf': [
                        {'$ref': '#/$defs/TextUIPart'},
                        {'$ref': '#/$defs/ReasoningUIPart'},
                        {'$ref': '#/$defs/ToolInputStreamingPart'},
                        {'$ref': '#/$defs/ToolInputAvailablePart'},
                        {'$ref': '#/$defs/ToolOutputAvailablePart'},
                        {'$ref': '#/$defs/ToolOutputErrorPart'},
                        {'$ref': '#/$defs/ToolApprovalRequestedPart'},
                        {'$ref': '#/$defs/ToolApprovalRespondedPart'},
                        {'$ref': '#/$defs/ToolOutputDeniedPart'},
                        {'$ref': '#/$defs/DynamicToolInputStreamingPart'},
                        {'$ref': '#/$defs/DynamicToolInputAvailablePart'},
                        {'$ref': '#/$defs/DynamicToolOutputAvailablePart'},
                        {'$ref': '#/$defs/DynamicToolOutputErrorPart'},
                        {'$ref': '#/$defs/DynamicToolApprovalRequestedPart'},
                        {'$ref': '#/$defs/DynamicToolApprovalRespondedPart'},
                        {'$ref': '#/$defs/DynamicToolOutputDeniedPart'},
                        {'$ref': '#/$defs/SourceUrlUIPart'},
                        {'$ref': '#/$defs/SourceDocumentUIPart'},
                        {'$ref': '#/$defs/FileUIPart'},
                        {'$ref': '#/$defs/DataUIPart'},
                        {'$ref': '#/$defs/StepStartUIPart'},
                    ]
                },
                'title': 'Parts',
                'type': 'array',
            },
        }
    )


@pytest.mark.parametrize(
    ('part', 'extra'),
    [
        pytest.param({'type': b'data-chart', 'data': 1}, None, id='bytes-type'),
        pytest.param({'text': 'hi', 'id': 42}, 'ignore', id='ignored-int-id'),
    ],
)
def test_vercel_ai_message_accepts_what_the_plain_union_accepts(
    part: dict[str, object], extra: Literal['ignore'] | None
) -> None:
    expected = TypeAdapter(UIMessagePart).validate_python(part, extra=extra)

    message = UIMessage.model_validate({'id': 'm', 'role': 'user', 'parts': [part]}, extra=extra)

    assert message.parts == [expected]


def _shared_metadata() -> object:
    shared: dict[str, object] = {'a': 1}
    return [shared, shared]


@pytest.mark.parametrize(
    ('make_messages', 'app_metadata'),
    [
        pytest.param(
            lambda: [{'id': 'm', 'role': 'user', 'parts': [{'type': b'data-chart', 'data': 1}, {'text': 'a'}]}],
            {},
            id='bytes',
        ),
        pytest.param(lambda: ({'id': 'm', 'role': 'user', 'parts': [{'type': 'text', 'text': 'a'}]},), {}, id='tuple'),
        pytest.param(lambda: [UIMessage(id='m', role='user', parts=[TextUIPart(text='a')])], {}, id='instances'),
        pytest.param(
            lambda: [{'id': 'm', 'role': 'user', 'metadata': {1: 2}, 'parts': [{'text': 'a'}]}],
            {1: 2},
            id='non-string-key',
        ),
        pytest.param(
            lambda: [{'id': 'm', 'role': 'user', 'metadata': _shared_metadata(), 'parts': [{'text': 'a'}]}],
            {},
            id='shared-value',
        ),
    ],
)
def test_vercel_ai_enqueued_messages_built_in_python(
    make_messages: Callable[[], object], app_metadata: dict[object, object]
) -> None:
    part = DataUIPart(type='data-enqueued-messages', data={'messages': make_messages()})

    loaded = VercelAIAdapter.load_messages([UIMessage(id='a', role='assistant', parts=[part])])

    expected = _loaded_user_prompt('a', ui_message_id='m', app_metadata=app_metadata)
    assert [(message.parts, message.metadata) for message in loaded] == expected


def test_ag_ui_enqueued_messages_accept_a_tuple_of_instances() -> None:
    content = {'messages': (UserMessage(id='u', content='hi'),)}
    activity = ActivityMessage(id='a', activity_type='pydantic_ai_enqueued_messages', content=content)

    loaded = AGUIAdapter.load_messages([activity])

    assert [(message.parts, message.metadata) for message in loaded] == _loaded_user_prompt('hi', ui_message_id='u')
