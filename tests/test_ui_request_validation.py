"""What the UI adapters report for a request body that fails validation.

Not VCR tests: request validation makes no model request.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import NotRequired

import pytest
from inline_snapshot import snapshot
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

from pydantic_ai import Agent
from pydantic_ai._utils import is_list, is_str_dict
from pydantic_ai.models.test import TestModel

from .conftest import try_import

with try_import() as imports_successful:
    from ag_ui.core import AssistantMessage, RunAgentInput, ToolMessage, UserMessage
    from starlette.requests import Request

    from pydantic_ai.ui.ag_ui import AGUIAdapter
    from pydantic_ai.ui.ag_ui._fail_fast import _FailFastRunAgentInput  # pyright: ignore[reportPrivateUsage]
    from pydantic_ai.ui.vercel_ai import VercelAIAdapter
    from pydantic_ai.ui.vercel_ai._adapter import request_data_ta
    from pydantic_ai.ui.vercel_ai.request_types import TextUIPart, UIMessage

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
    assert len(errors) == 1


def lists(schema: object) -> Iterator[dict[str, object]]:
    if is_str_dict(schema):
        if schema.get('type') == 'list':
            yield schema
        for value in schema.values():
            yield from lists(value)
    elif is_list(schema):
        for value in schema:
            yield from lists(value)


@pytest.mark.parametrize('adapter', ['ag-ui', 'vercel-ai'])
def test_every_list_a_client_sends_fails_fast(adapter: str) -> None:
    """A list without `fail_fast` costs one error per invalid item."""
    if adapter == 'ag-ui':
        schema = _FailFastRunAgentInput.__pydantic_core_schema__
    else:
        schema = request_data_ta.core_schema
    found = list(lists(schema))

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


@pytest.mark.parametrize(
    'body',
    [
        pytest.param(vercel_body(1, 2, 3), id='messages'),
        pytest.param(vercel_body({'id': 'm', 'role': 'user', 'parts': [1, 2, 3]}), id='parts'),
        pytest.param(vercel_part(type='hologram'), id='unknown-type'),
        pytest.param(vercel_part(type='tool-x', toolCallId='c', state=['input-streaming']), id='non-string-state'),
    ],
)
async def test_vercel_ai_reports_one_error(body: bytes) -> None:
    status, errors = await post(VercelAIAdapter, body)

    assert status == 422
    assert len(errors) == 1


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
    with pytest.raises(ValidationError) as exc_info:
        UIMessage.model_validate({'id': 'm', 'role': 'user', 'parts': [TextUIPart(text='a'), object()]})

    assert [error['type'] for error in exc_info.value.errors()] == ['union_tag_not_found']


@pytest.mark.parametrize('count', [10, 11])
async def test_error_list_is_replaced_by_a_count_above_ten(count: int) -> None:
    extra = {f'key{i}': 1 for i in range(count)}

    status, errors = await post(VercelAIAdapter, vercel_part(type='text', text='hi', **extra))

    assert status == 422
    if count == 10:
        assert [(error['type'], error.get('input')) for error in errors] == [('extra_forbidden', 1)] * 10
    else:
        assert errors == snapshot([{'type': 'too_many_errors', 'loc': [], 'msg': '11 validation errors'}])
